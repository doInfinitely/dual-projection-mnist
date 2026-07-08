"""MCTS over network mutants — adapted from Remy's The_Monte
(https://github.com/doInfinitely/The_Monte); tree.py/ucb.py vendored
unchanged in monte/.

Mapping: node = an edit (layer, row, new P/N row) relative to its parent, so
a root->node path is a multi-edit PLAN; expansion = one constraint-preserving
move (A/C/D/G) via the delta trainer's propose_rows; reward = accuracy on a
fresh minibatch (noisy — Q averages it over visits); UCB1 with virtual loss
balances deepening good plans vs revisiting abandoned branches.

Receding horizon: every --commit-every iterations, re-root at the
most-visited child (the committed move), so the search marches like the
annealer but looks ahead through the tree before each commit. Progressive
widening (children <= cw * N^alpha) keeps the tree from going wide-shallow.
"""
import argparse
import math
import time
import torch
import numpy as np
from common import (load_mnist, apply_activation, beam_forward,
                    check_constraints, evaluate, save_artifact, count_params)
from train_anneal_delta import propose_rows, grid_dist2, geo
from monte.tree import MCTSTree
from monte.ucb import select_child


def materialize(tree, edits, node_id, root_state):
    """Apply the root->node edit path (last write per (layer,row) wins)."""
    path = []
    nid = node_id
    while nid is not None:
        path.append(nid)
        nid = tree.nodes[nid].parent_id
    P0, N0, P1, N1 = [t.clone() for t in root_state]
    seen = set()
    for nid in path:  # leaf -> root; first write per (l,r) wins = last edit
        if nid not in edits:
            continue
        l, r, nP, nN = edits[nid]
        if (l, r) in seen:
            continue
        seen.add((l, r))
        if l == 0:
            P0[r], N0[r] = nP, nN
        else:
            P1[r], N1[r] = nP, nN
    return P0, N0, P1, N1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--k", type=int, default=64, help="expansions per iter")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--c", type=float, default=0.03, help="UCB exploration")
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--cw", type=float, default=1.5)
    ap.add_argument("--pw-alpha", type=float, default=0.5)
    ap.add_argument("--commit-every", type=int, default=10,
                    help="0 = global-tree mode: never re-root, max-backup, "
                         "fixed reward batch, prune at --node-cap")
    ap.add_argument("--fixed-reward-batch", type=int, default=512)
    ap.add_argument("--node-cap", type=int, default=120000)
    ap.add_argument("--moves", default="ACDG")
    ap.add_argument("--edits", type=int, default=16)
    ap.add_argument("--edits-final", type=int, default=2)
    ap.add_argument("--dN", type=float, default=0.05)
    ap.add_argument("--dN-final", type=float, default=0.005)
    ap.add_argument("--transfer", type=float, default=0.05)
    ap.add_argument("--transfer-final", type=float, default=0.005)
    ap.add_argument("--blob-radius", type=float, default=6.0)
    ap.add_argument("--blob-radius-final", type=float, default=0.8)
    ap.add_argument("--blob-strength", type=float, default=2.0)
    ap.add_argument("--pair-alpha", type=float, default=0.3)
    ap.add_argument("--pair-alpha-final", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--viz-port", type=int, default=0,
                    help="serve a live tree dashboard on this port")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model_mcts.npz")
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    xtr_np, ytr_np, xte_np, yte_np = load_mnist()
    xval = torch.tensor(xtr_np[55000:], dtype=torch.float32, device=dev)
    yval = torch.tensor(ytr_np[55000:], device=dev)
    xtr = torch.tensor(xtr_np[:55000], dtype=torch.float32, device=dev)
    ytr = torch.tensor(ytr_np[:55000], device=dev)
    xte = torch.tensor(xte_np, dtype=torch.float32, device=dev)
    yte = torch.tensor(yte_np, device=dev)

    H = args.hidden
    acts = ["relu", "relu"]
    P0 = torch.softmax(torch.randn(H, 785, generator=gen, device=dev) * 0.5,
                       dim=1)
    N0 = torch.zeros(H, 785, device=dev)
    P1 = torch.softmax(torch.randn(10, H + 1, generator=gen, device=dev) * 0.5,
                       dim=1)
    N1 = torch.zeros(10, H + 1, device=dev)
    root_state = (P0, N0, P1, N1)
    n_params = count_params([P0, P1], [N0, N1])
    pixel_d2 = grid_dist2(28, dev)
    side = int(round(H ** 0.5))
    hidden_d2 = grid_dist2(side, dev)
    layer_w = torch.tensor([785.0 * H, (H + 1) * 10.0], device=dev)
    layer_w /= layer_w.sum()
    move_kinds = {"A": "A", "C": "C", "D": "blob", "G": "pair"}
    letters = list(args.moves)

    tree = MCTSTree()
    root = tree.add_node("root")
    edits = {}  # node_id -> (layer, row, newP, newN)
    global_mode = args.commit_every == 0
    maxR = {root.node_id: -float("inf")}  # best reward in subtree (global mode)
    best_reward, best_leaf = -float("inf"), root.node_id
    if global_mode:
        fidx = torch.randint(0, len(xtr), (args.fixed_reward_batch,),
                             generator=gen, device=dev)
        xfix, yfix = xtr[fidx], ytr[fidx]
    cum_flops = 0
    best_acc, best_state = -1.0, None
    commits = 0
    last_val = 0.0
    if args.viz_port:
        import mcts_viz
        mcts_viz.serve(args.viz_port)
        print(f"live dashboard: http://localhost:{args.viz_port}/", flush=True)
    t0 = time.time()
    print(f"MCTS arch [784, {H}, 10] params={n_params:,} k={args.k}/iter "
          f"c={args.c} pw={args.cw}*N^{args.pw_alpha} "
          f"commit_every={args.commit_every} moves={args.moves}", flush=True)

    for it in range(args.iters):
        frac = it / max(1, args.iters - 1)
        if args.viz_port:  # live-tunable knobs from the dashboard
            import mcts_viz
            c_live = float(mcts_viz.PARAMS.get("c", args.c))
            step_mult = float(mcts_viz.PARAMS.get("step_mult", 1.0))
            k_live = max(1, int(mcts_viz.PARAMS.get("k", args.k)))
        else:
            c_live, step_mult, k_live = args.c, 1.0, args.k
        sched = {
            "edits": max(1, round(geo(args.edits, args.edits_final, frac))),
            "dN": geo(args.dN, args.dN_final, frac) * step_mult,
            "transfer": geo(args.transfer, args.transfer_final,
                            frac) * step_mult,
            "blob_amt": geo(args.blob_strength, args.blob_strength / 10,
                            frac) * step_mult,
            "pair_alpha": min(0.95, geo(args.pair_alpha, args.pair_alpha_final,
                                        frac) * step_mult),
        }
        rad_D = geo(args.blob_radius, args.blob_radius_final, frac)

        # ---- selection: K root-to-target walks with virtual loss ----
        targets = []
        for _ in range(k_live):
            nid = tree.root_id
            while True:
                node = tree.nodes[nid]
                width = max(1, math.ceil(args.cw * (node.N + 1)
                                         ** args.pw_alpha))
                kids = [tree.nodes[c] for c in node.children]
                if len(kids) < width:
                    break  # expand here
                if global_mode:
                    # max-backup UCB: best descendant reward + exploration
                    n_p = node.N + node.VL
                    nxt = max(kids, key=lambda ch: (
                        maxR.get(ch.node_id, -1e9)
                        + c_live * math.sqrt(math.log(n_p + 1)
                                             / (ch.N + ch.VL + 1))))
                else:
                    nxt = select_child(node, kids, c_live, 1.0, 1.0)
                if nxt is None:
                    break
                nid = nxt.node_id
            targets.append(nid)
            # virtual loss along the path so the K walks spread out
            w = nid
            while w is not None:
                tree.nodes[w].VL += 1
                w = tree.nodes[w].parent_id

        # ---- expansion: one move per target ----
        parents_mat = [materialize(tree, edits, nid, root_state)
                       for nid in targets]
        children = []
        for i, nid in enumerate(targets):
            mv = letters[torch.randint(0, len(letters), (1,), generator=gen,
                                       device=dev).item()]
            l = 0 if mv == "D" else torch.multinomial(
                layer_w, 1, generator=gen).item()
            R = H if l == 0 else 10
            r = torch.randint(0, R, (1,), generator=gen, device=dev)
            pP0, pN0, pP1, pN1 = parents_mat[i]
            Pl, Nl = (pP0, pN0) if l == 0 else (pP1, pN1)
            sched["radius"] = rad_D if l == 0 else geo(2.5, 0.4, frac)
            d2 = pixel_d2 if l == 0 else hidden_d2
            nP, nN = propose_rows(Pl[r], Nl[r], move_kinds[mv], sched, d2, gen)
            child = tree.add_node(f"{mv}:l{l}r{r.item()}", parent_id=nid,
                                  operator=mv)
            edits[child.node_id] = (l, r.item(), nP[0], nN[0])
            cP = [t.clone() for t in parents_mat[i]]
            if l == 0:
                cP[0][r.item()], cP[1][r.item()] = nP[0], nN[0]
            else:
                cP[2][r.item()], cP[3][r.item()] = nP[0], nN[0]
            children.append((child.node_id, cP))

        # ---- batched evaluation (fixed batch in global mode: max-backup
        # over noisy rewards is winner's-cursed, so rewards must be
        # deterministic per network) ----
        if global_mode:
            xb, yb = xfix, yfix
        else:
            bidx = torch.randint(0, len(xtr), (args.batch,), generator=gen,
                                 device=dev)
            xb, yb = xtr[bidx], ytr[bidx]
        Ps0 = torch.stack([c[1][0] for c in children])
        Ns0 = torch.stack([c[1][1] for c in children])
        Ps1 = torch.stack([c[1][2] for c in children])
        Ns1 = torch.stack([c[1][3] for c in children])
        _, z = beam_forward([Ps0, Ps1], [Ns0, Ns1], acts, xb, return_z=True)
        # reward = -CE: accuracy is a step function (flat at init since
        # single-row edits rarely flip an argmax); CE carries dense signal
        bs_used = len(yb)
        rewards = -torch.nn.functional.cross_entropy(
            (z * args.logit_scale).reshape(len(children) * bs_used, 10),
            yb.repeat(len(children)), reduction="none"
        ).view(len(children), bs_used).mean(dim=1)
        cum_flops += 2 * k_live * bs_used * n_params

        # ---- backpropagation + clear virtual loss ----
        for (cid, _), rew in zip(children, rewards.tolist()):
            nid = cid
            while nid is not None:
                n = tree.nodes[nid]
                n.N += 1
                n.W += rew
                if global_mode:
                    maxR[nid] = max(maxR.get(nid, -float("inf")), rew)
                nid = n.parent_id
            if global_mode and rew > best_reward:
                best_reward, best_leaf = rew, cid
        for nid in targets:
            w = nid
            while w is not None:
                tree.nodes[w].VL = max(0, tree.nodes[w].VL - 1)
                w = tree.nodes[w].parent_id

        if args.viz_port and (it + 1) % 5 == 0:
            import mcts_viz
            mcts_viz.publish(tree, {
                "iter": it + 1, "commits": commits,
                "nodes": len(tree.nodes),
                "maxdepth": max(n.depth - tree.nodes[tree.root_id].depth
                                for n in tree.nodes.values()),
                "q_root": tree.nodes[tree.root_id].Q,
                "val_acc": last_val, "best": best_acc,
                "flops": f"{cum_flops:.2e}"},
                scores=maxR if global_mode else None)

        # ---- global mode: prune worst leaves at the node cap ----
        if global_mode and len(tree.nodes) > args.node_cap:
            while len(tree.nodes) > args.node_cap * 0.7:
                leaves = [n for n in tree.nodes.values()
                          if not n.children and n.node_id != tree.root_id]
                leaves.sort(key=lambda n: maxR.get(n.node_id, -1e9))
                for n in leaves[:max(1, len(leaves) // 3)]:
                    tree.nodes[n.parent_id].children.remove(n.node_id)
                    del tree.nodes[n.node_id]
                    edits.pop(n.node_id, None)
                    maxR.pop(n.node_id, None)

        # ---- receding-horizon commit: re-root at most-visited child ----
        if not global_mode and (it + 1) % args.commit_every == 0:
            rootn = tree.nodes[tree.root_id]
            if rootn.children:
                bestc = max((tree.nodes[c] for c in rootn.children),
                            key=lambda n: (n.N, n.Q))
                l, r, nP, nN = edits[bestc.node_id]
                if l == 0:
                    root_state[0][r], root_state[1][r] = nP, nN
                else:
                    root_state[2][r], root_state[3][r] = nP, nN
                # drop committed edit; child's subtree becomes the tree
                del edits[bestc.node_id]
                bestc.parent_id = None
                tree.root_id = bestc.node_id
                commits += 1

        if (it + 1) % args.eval_every == 0 or it == args.iters - 1:
            if global_mode and best_leaf in tree.nodes:
                eval_nid = best_leaf  # best-reward leaf anywhere in the tree
            else:
                eval_nid = tree.root_id
            cur = materialize(tree, edits, eval_nid, root_state)
            acc = evaluate([cur[0], cur[2]], [cur[1], cur[3]], acts,
                           xval, yval)
            last_val = acc
            if acc > best_acc:
                best_acc = acc
                best_state = [t.clone() for t in cur]
            depth = max(n.depth for n in tree.nodes.values())
            print(f"iter {it+1:5d} nodes={len(tree.nodes):6d} "
                  f"commits={commits:5d} maxdepth={depth:3d} "
                  f"Q_root={tree.nodes[tree.root_id].Q:.3f} "
                  f"val_acc={acc:.4f} best={best_acc:.4f} "
                  f"t={time.time()-t0:.0f}s ~fwd_flops={cum_flops:.2e}",
                  flush=True)

    bP = [best_state[0].double(), best_state[2].double()]
    bN = [best_state[1].double(), best_state[3].double()]
    bP = [(P / P.sum(dim=1, keepdim=True)) for P in bP]
    bN = [N.clamp(0, 1) for N in bN]
    problems = check_constraints(bP, bN)
    acc_te = evaluate(bP, bN, acts, xte.double(), yte)
    print(f"FINAL test_acc={acc_te:.4f} best_val={best_acc:.4f} "
          f"time={time.time()-t0:.0f}s total_fwd_flops={cum_flops:.2e} "
          f"constraints={'OK' if not problems else problems}")
    save_artifact(args.out, bP, bN, acts)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

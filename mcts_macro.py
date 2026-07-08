"""MCTS over MACRO-actions: each tree node is a network reached by running a
chunk of delta-eval annealing under one strategy (operator mix x step scale).
The tree plans the SCHEDULE, not individual synapses — depth ~40 commits
instead of ~15,000 edits, and every expansion is real optimization.

Fixes both failure modes of edit-level MCTS: evaluation cost (the chunk engine
is the event-driven delta evaluator) and depth mismatch (solutions are tens of
macro-decisions deep, matching what UCB can actually search).
"""
import argparse
import math
import time
import torch
from common import (load_mnist, apply_activation, evaluate, check_constraints,
                    save_artifact, count_params)
from train_anneal_delta import propose_rows, grid_dist2, FunctionalGraph
from monte.tree import MCTSTree
from monte.ucb import select_child

#            name          letters  step  edits
MACROS = [("xfine-AC",     "AC",    0.15, 1),
          ("fine-AC",      "AC",    0.4,  2),
          ("mid-AGGC",     "AGGC",  1.0,  4),
          ("coarse-blob",  "ADDG",  2.0,  8),
          ("blob-mid",     "ADDG",  1.0,  4),
          ("func-EH",      "ACEH",  1.0,  4),
          ("func-fine",    "ACEH",  0.4,  2),
          ("topo-F",       "ACFF",  1.0,  4),
          ("pair-GC",      "GGC",   1.0,  4),
          ("inhib-A",      "AAAC",  1.0,  6)]


def anneal_chunk(state, macro, steps, xtr, ytr, gen, dev, act, pixel_d2,
                 hidden_d2, fg, scale=30.0, B=4, M=15, bs=256):
    """Run `steps` of greedy beam delta-annealing from `state` under `macro`.
    Returns (new_state, flops)."""
    name, letters, smult, edits = macro
    H = state[0].shape[0]
    P0 = state[0].unsqueeze(0).repeat(B, 1, 1)
    N0 = state[1].unsqueeze(0).repeat(B, 1, 1)
    P1 = state[2].unsqueeze(0).repeat(B, 1, 1)
    N1 = state[3].unsqueeze(0).repeat(B, 1, 1)
    n_params = count_params([P0[0], P1[0]], [N0[0], N1[0]])
    sched = {"edits": edits, "dN": 0.02 * smult, "transfer": 0.02 * smult,
             "blob_amt": min(2.5, 0.6 * smult),
             "pair_alpha": min(0.9, 0.15 * smult)}
    rad_D = min(8.0, max(0.8, 2.0 * smult))
    rad_F = min(3.0, max(0.4, 0.8 * smult))
    diff_t = 0.3 * smult
    if any(m in letters for m in "EH"):
        fg.refresh(P0[0], N0[0])
    layer_w = torch.tensor([785.0 * H, (H + 1) * 10.0], device=dev)
    layer_w /= layer_w.sum()
    codes = torch.tensor([{"A": 0, "C": 1, "D": 2, "F": 3, "G": 4, "E": 5,
                           "H": 6}[m] for m in letters], device=dev)
    G = B * M
    C = B + G
    flops = 0

    for _ in range(steps):
        bidx = torch.randint(0, len(xtr), (bs,), generator=gen, device=dev)
        xb, yb = xtr[bidx], ytr[bidx]
        a1 = torch.cat([xb, torch.ones(bs, 1, device=dev)], dim=1)
        W0, W1 = P0 - N0, P1 - N1
        z1 = torch.einsum("bk,phk->pbh", a1, W0)
        h = apply_activation(z1, act)
        h1 = torch.cat([h, torch.ones(B, bs, 1, device=dev)], dim=2)
        zout = torch.einsum("pbk,ptk->pbt", h1, W1)
        flops += 2 * B * bs * n_params

        pm = torch.arange(G, device=dev) % B
        mv = codes[torch.randint(0, len(codes), (G,), generator=gen,
                                 device=dev)]
        lay = torch.multinomial(layer_w, G, replacement=True, generator=gen)
        lay = torch.where(mv == 2, torch.zeros_like(lay), lay)
        lay = torch.where((mv == 3) | (mv == 5) | (mv == 6),
                          torch.ones_like(lay), lay)
        kind_map = torch.tensor([0, 1, 2, 2, 3, 4, 5], device=dev)
        kind = kind_map[mv]
        rows = torch.where(
            lay == 0, torch.randint(0, H, (G,), generator=gen, device=dev),
            torch.randint(0, 10, (G,), generator=gen, device=dev))

        losses = torch.empty(C, device=dev)
        losses[:B] = torch.nn.functional.cross_entropy(
            (zout * scale).reshape(B * bs, 10), yb.repeat(B),
            reduction="none").view(B, bs).mean(dim=1)
        new_rows = {0: (torch.zeros(G, 785, device=dev),
                        torch.zeros(G, 785, device=dev)),
                    1: (torch.zeros(G, H + 1, device=dev),
                        torch.zeros(G, H + 1, device=dev))}
        flat_z1 = z1.permute(0, 2, 1).reshape(B * H, bs)
        flat_h = h.permute(0, 2, 1).reshape(B * H, bs)
        flat_W1c = W1.permute(0, 2, 1).reshape(B * (H + 1), 10)
        for l in (0, 1):
            for kd in (0, 1, 2, 3, 4, 5):
                sel = ((lay == l) & (kind == kd)).nonzero().squeeze(1)
                if len(sel) == 0:
                    continue
                p, r = pm[sel], rows[sel]
                Pl, Nl = (P0, N0) if l == 0 else (P1, N1)
                sched["radius"] = rad_D if l == 0 else rad_F
                d2 = pixel_d2 if l == 0 else hidden_d2
                if kd >= 4:
                    g = len(sel)
                    newP, newN = Pl[p, r].clone(), Nl[p, r]
                    c1 = torch.randint(0, H, (g,), generator=gen, device=dev)
                    m1 = fg.masks(c1, diff_t)
                    m1 = torch.cat([m1, torch.zeros(g, 1, device=dev)], dim=1)
                    if kd == 4:
                        sign = torch.randint(0, 2, (g, 1), generator=gen,
                                             device=dev).to(newP.dtype) * 2 - 1
                        newP.mul_(torch.exp(sign * sched["blob_amt"] * m1))
                        newP.div_(newP.sum(dim=1, keepdim=True))
                    else:
                        c2 = torch.randint(0, H, (g,), generator=gen,
                                           device=dev)
                        m2 = fg.masks(c2, diff_t)
                        m2 = torch.cat([m2, torch.zeros(g, 1, device=dev)],
                                       dim=1)
                        take = newP * sched["pair_alpha"] * m1
                        tau = take.sum(dim=1, keepdim=True)
                        give = tau * m2 / (m2.sum(dim=1, keepdim=True) + 1e-12)
                        newP = newP - take + give
                else:
                    nm = ("A", "C", "blob", "pair")[kd]
                    newP, newN = propose_rows(Pl[p, r], Nl[p, r], nm, sched,
                                              d2, gen)
                dW = (newP - newN) - (Pl[p, r] - Nl[p, r])
                if l == 0:
                    dz = torch.einsum("gk,bk->gb", dW, a1)
                    znew = flat_z1[p * H + r]
                    dh = apply_activation(znew + dz, act) - flat_h[p * H + r]
                    w1col = flat_W1c[p * (H + 1) + r]
                    zm = zout[p] + torch.einsum("gb,gt->gbt", dh, w1col)
                    flops += 2 * len(sel) * bs * (785 + 11)
                else:
                    dzo = torch.einsum("gk,gbk->gb", dW, h1[p])
                    zm = zout[p].clone()
                    zm.scatter_add_(2, r.view(-1, 1, 1).expand(-1, bs, 1),
                                    dzo.unsqueeze(2))
                    flops += 2 * len(sel) * bs * (H + 1)
                losses[B + sel] = torch.nn.functional.cross_entropy(
                    (zm * scale).reshape(len(sel) * bs, 10),
                    yb.repeat(len(sel)), reduction="none"
                ).view(len(sel), bs).mean(dim=1)
                new_rows[l][0][sel] = newP
                new_rows[l][1][sel] = newN

        surv = losses.argsort()[:B]  # greedy: the chunk exploits
        nP0, nN0, nP1, nN1 = [], [], [], []
        for s in surv.tolist():
            pi = s if s < B else pm[s - B].item()
            cP0, cN0 = P0[pi].clone(), N0[pi].clone()
            cP1, cN1 = P1[pi].clone(), N1[pi].clone()
            if s >= B:
                gi = s - B
                l = lay[gi].item()
                r_ = rows[gi].item()
                if l == 0:
                    cP0[r_], cN0[r_] = new_rows[0][0][gi], new_rows[0][1][gi]
                else:
                    cP1[r_], cN1[r_] = new_rows[1][0][gi], new_rows[1][1][gi]
            nP0.append(cP0); nN0.append(cN0); nP1.append(cP1); nN1.append(cN1)
        P0, N0 = torch.stack(nP0), torch.stack(nN0)
        P1, N1 = torch.stack(nP1), torch.stack(nN1)

    return (P0[0], N0[0], P1[0], N1[0]), flops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--iters", type=int, default=240)
    ap.add_argument("--chunk-steps", type=int, default=120)
    ap.add_argument("--commit-every", type=int, default=6)
    ap.add_argument("--c", type=float, default=0.02)
    ap.add_argument("--eval-batch", type=int, default=4096)
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--viz-port", type=int, default=0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model_macro.npz")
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
    act = "relu"
    pixel_d2 = grid_dist2(28, dev)
    side = int(round(H ** 0.5))
    hidden_d2 = grid_dist2(side, dev)
    fg = FunctionalGraph(xtr[:512], act)
    fidx = torch.randint(0, len(xtr), (args.eval_batch,), generator=gen,
                         device=dev)
    xfix, yfix = xtr[fidx], ytr[fidx]

    def reward(state):
        ones = torch.ones(len(xfix), 1, device=dev)
        a = xfix
        for P, N in ((state[0], state[1]), (state[2], state[3])):
            a1 = torch.cat([a, ones], dim=1)
            z = a1 @ (P - N).T
            a = apply_activation(z, act)
        return -torch.nn.functional.cross_entropy(
            z * args.logit_scale, yfix).item()

    root_state = (
        torch.softmax(torch.randn(H, 785, generator=gen, device=dev) * 0.5,
                      dim=1),
        torch.zeros(H, 785, device=dev),
        torch.softmax(torch.randn(10, H + 1, generator=gen, device=dev) * 0.5,
                      dim=1),
        torch.zeros(10, H + 1, device=dev))
    tree = MCTSTree()
    root = tree.add_node("root", operator="root")
    states = {root.node_id: root_state}
    cum_flops = 0
    best_acc, best_state = -1.0, None
    commits = 0
    last_val = 0.0
    if args.viz_port:
        import mcts_viz
        mcts_viz.serve(args.viz_port)
        print(f"live dashboard: http://localhost:{args.viz_port}/", flush=True)
    t0 = time.time()
    print(f"macro-MCTS arch [784, {H}, 10] chunk={args.chunk_steps} steps "
          f"macros={[m[0] for m in MACROS]} commit_every={args.commit_every}",
          flush=True)

    for it in range(args.iters):
        # ---- select: descend UCB; expand first node with an untried macro --
        nid = tree.root_id
        while True:
            node = tree.nodes[nid]
            tried = {tree.nodes[c].created_by_operator for c in node.children}
            untried = [m for m in MACROS if m[0] not in tried]
            if untried:
                break
            kids = [tree.nodes[c] for c in node.children]
            nxt = select_child(node, kids, args.c, 1.0, 1.0)
            if nxt is None:
                break
            nid = nxt.node_id
        macro = untried[torch.randint(0, len(untried), (1,), generator=gen,
                                      device=dev).item()]

        # ---- expand: run the chunk ----
        child_state, fl = anneal_chunk(states[nid], macro, args.chunk_steps,
                                       xtr, ytr, gen, dev, act, pixel_d2,
                                       hidden_d2, fg,
                                       scale=args.logit_scale)
        cum_flops += fl
        child = tree.add_node(macro[0], parent_id=nid, operator=macro[0])
        states[child.node_id] = child_state
        rew = reward(child_state)
        cum_flops += 2 * args.eval_batch * 101780

        # ---- backprop ----
        w = child.node_id
        while w is not None:
            n = tree.nodes[w]
            n.N += 1
            n.W += rew
            w = n.parent_id

        # ---- receding-horizon commit over macro-decisions ----
        if (it + 1) % args.commit_every == 0:
            rootn = tree.nodes[tree.root_id]
            if rootn.children:
                bestc = max((tree.nodes[c] for c in rootn.children),
                            key=lambda n: (n.N, n.Q))
                # free every state outside the committed subtree
                keep = set()
                stack = [bestc.node_id]
                while stack:
                    x = stack.pop()
                    keep.add(x)
                    stack.extend(tree.nodes[x].children)
                for k in list(states):
                    if k not in keep:
                        del states[k]
                bestc.parent_id = None
                tree.root_id = bestc.node_id
                commits += 1
                acc = evaluate([states[bestc.node_id][0],
                                states[bestc.node_id][2]],
                               [states[bestc.node_id][1],
                                states[bestc.node_id][3]],
                               [act, act], xval, yval)
                last_val = acc
                if acc > best_acc:
                    best_acc = acc
                    best_state = [t.clone() for t in states[bestc.node_id]]
                print(f"it {it+1:4d} commit {commits:3d} -> {bestc.node_id[:8]}"
                      f" ({tree.nodes[tree.root_id].created_by_operator})"
                      f" val={acc:.4f} best={best_acc:.4f}"
                      f" t={time.time()-t0:.0f}s ~flops={cum_flops:.2e}",
                      flush=True)

        if args.viz_port:
            import mcts_viz
            mcts_viz.publish(tree, {
                "iter": it + 1, "commits": commits, "nodes": len(tree.nodes),
                "maxdepth": max(n.depth - tree.nodes[tree.root_id].depth
                                for n in tree.nodes.values() if
                                n.node_id in states),
                "q_root": tree.nodes[tree.root_id].Q,
                "val_acc": last_val, "best": best_acc,
                "flops": f"{cum_flops:.2e}"})

    bP = [best_state[0].double(), best_state[2].double()]
    bN = [best_state[1].double(), best_state[3].double()]
    bP = [(P / P.sum(dim=1, keepdim=True)) for P in bP]
    bN = [N.clamp(0, 1) for N in bN]
    problems = check_constraints(bP, bN)
    acc_te = evaluate(bP, bN, [act, act], xte.double(), yte)
    print(f"FINAL test_acc={acc_te:.4f} best_val={best_acc:.4f} "
          f"time={time.time()-t0:.0f}s total_fwd_flops={cum_flops:.2e} "
          f"constraints={'OK' if not problems else problems}")
    save_artifact(args.out, bP, bN, [act, act])
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

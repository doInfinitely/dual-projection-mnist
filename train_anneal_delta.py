"""Annealing + beam search with DELTA EVALUATION (event-driven scoring).

Insight (Remy's): a mutation touches one row of one weight matrix, so almost
nothing downstream changes. Instead of a full forward pass per candidate:
  - cache the B parent networks' activations on the step's minibatch,
  - represent each mutant as (parent, layer, row, new_row) — an edit,
  - score it by propagating only the delta:
      layer-0 edit: dz_r = a1 @ dW_row  (one hidden neuron shifts)
                    dh_r = act(z_r + dz_r) - h_r
                    dz_out = outer(dh_r, W_out[:, r])   (rank-1)
      layer-1 edit: dz_out[class r] = h1 @ dW_row
  - materialize weights only for the <=B survivors.

Cost per mutant-example ~ (K + 10) MACs instead of a full ~100k-param
forward: ~50-100x cheaper scoring. Exact, not approximate (self-check
compares against the full forward).

Two-layer nets (784 -> H -> 10). Moves: A (N-edge deltas), C (P transfers),
D (pixel-grid blob on layer 0), F (hidden-grid blob on layer 1). One move,
one row per mutant. --moves-late anneals the move mix.
"""
import argparse
import time
import torch
import numpy as np
from common import (load_mnist, apply_activation, check_constraints,
                    evaluate, save_artifact, count_params)
from row_solver import hidden_acts, solve_output


class FunctionalGraph:
    """Heat kernel on a correlation graph over the hidden neurons,
    re-derived from the current best network's activations."""

    def __init__(self, xprobe, act, k=8):
        self.xprobe = xprobe
        self.act = act
        self.k = k
        self.U = None
        self.lam = None

    @torch.no_grad()
    def refresh(self, P0, N0):
        ones = torch.ones(len(self.xprobe), 1, device=self.xprobe.device)
        a1 = torch.cat([self.xprobe, ones], dim=1)
        hh = apply_activation(a1 @ (P0 - N0).T, self.act)
        hh = hh - hh.mean(dim=0)
        hh = hh / (hh.norm(dim=0) + 1e-8)
        corr = (hh.T @ hh).clamp(min=0)
        corr.fill_diagonal_(0)
        topk = corr.topk(self.k, dim=1)
        A = torch.zeros_like(corr)
        A.scatter_(1, topk.indices, topk.values)
        A = torch.maximum(A, A.T)
        L = torch.diag(A.sum(dim=1)) - A
        self.lam, self.U = torch.linalg.eigh(L)

    def masks(self, centers, t):
        cols = self.U[centers] * torch.exp(-t * self.lam)
        m = (cols @ self.U.T).clamp(min=0)
        return m / (m.max(dim=1, keepdim=True).values + 1e-12)


def grid_dist2(side, dev):
    yy, xx = torch.meshgrid(torch.arange(side, device=dev, dtype=torch.float32),
                            torch.arange(side, device=dev, dtype=torch.float32),
                            indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    return torch.cdist(pts, pts) ** 2


def geo(a, b, frac):
    return a * (b / a) ** frac


def propose_rows(Wrow_P, Wrow_N, move, sched, d2, gen):
    """Given current P/N rows (G, K) for a homogeneous move group, return the
    group's new P and N rows. move in {'A','C','blob'}."""
    G, K = Wrow_P.shape
    dev = Wrow_P.device
    e = sched["edits"]
    newP, newN = Wrow_P.clone(), Wrow_N.clone()
    if move == "A":
        k = torch.randint(0, K, (G, e), generator=gen, device=dev)
        d = (torch.randint(-1, 2, (G, e), generator=gen, device=dev)
             .to(newN.dtype)) * sched["dN"]
        newN.scatter_add_(1, k, d)
        newN.clamp_(0, 1)
    elif move == "C":
        lat = sched.get("lattice", 0)
        if lat:
            # exact delta-token transfers, applied sequentially so collisions
            # can never overdraw and the row stays on the lattice
            for _ in range(e):
                j = torch.randint(0, K, (G, 1), generator=gen, device=dev)
                k = torch.randint(0, K, (G, 1), generator=gen, device=dev)
                amt = torch.minimum(torch.full((G, 1), lat, device=dev),
                                    newP.gather(1, j))
                newP.scatter_add_(1, j, -amt)
                newP.scatter_add_(1, k, amt)
        else:
            j = torch.randint(0, K, (G, e), generator=gen, device=dev)
            k = torch.randint(0, K, (G, e), generator=gen, device=dev)
            amt = torch.rand(G, e, generator=gen,
                             device=dev) * sched["transfer"]
            amt = torch.minimum(amt, newP.gather(1, j))
            newP.scatter_add_(1, j, -amt)
            newP.scatter_add_(1, k, amt)
            newP.clamp_(min=0)
            newP.div_(newP.sum(dim=1, keepdim=True))
    elif move == "blob":  # tilt (D on layer 0, F on layer 1); constant col excluded
        ctr = torch.randint(0, d2.shape[0], (G,), generator=gen, device=dev)
        mask = torch.exp(-d2[ctr] / (2 * sched["radius"] ** 2))
        mask = torch.cat([mask, torch.zeros(G, 1, device=dev)], dim=1)
        sign = torch.randint(0, 2, (G, 1), generator=gen,
                             device=dev).to(newP.dtype) * 2 - 1
        newP.mul_(torch.exp(sign * sched["blob_amt"] * mask))
        newP.div_(newP.sum(dim=1, keepdim=True))
    else:  # "pair": blob-pair transfer — move mass from blob 1 to blob 2.
        # take_i = alpha*row_i*m1_i can never overdraw; the same total is
        # deposited shaped like blob 2, so the sum is preserved exactly and
        # empty sinks can be seeded. radius -> 0 recovers move C exactly.
        c1 = torch.randint(0, d2.shape[0], (G,), generator=gen, device=dev)
        c2 = torch.randint(0, d2.shape[0], (G,), generator=gen, device=dev)
        m1 = torch.exp(-d2[c1] / (2 * sched["radius"] ** 2))
        m2 = torch.exp(-d2[c2] / (2 * sched["radius"] ** 2))
        m1 = torch.cat([m1, torch.zeros(G, 1, device=dev)], dim=1)
        m2 = torch.cat([m2, torch.zeros(G, 1, device=dev)], dim=1)
        lat = sched.get("lattice", 0)
        if lat:
            # token version: sample sources by mass under blob 1, sinks by
            # blob 2 shape, move exactly one delta-token per edit
            for _ in range(e):
                psrc = newP * m1 + 1e-12
                j = torch.multinomial(psrc, 1, generator=gen)
                k = torch.multinomial(m2 + 1e-12, 1, generator=gen)
                amt = torch.minimum(torch.full((G, 1), lat, device=dev),
                                    newP.gather(1, j))
                newP.scatter_add_(1, j, -amt)
                newP.scatter_add_(1, k, amt)
        else:
            take = newP * sched["pair_alpha"] * m1
            tau = take.sum(dim=1, keepdim=True)
            give = tau * m2 / (m2.sum(dim=1, keepdim=True) + 1e-12)
            newP = newP - take + give
    return newP, newN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--act", default="relu")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--mutants", type=int, default=31)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--batch-final", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--edits", type=int, default=16)
    ap.add_argument("--edits-final", type=int, default=2)
    ap.add_argument("--dN", type=float, default=0.05)
    ap.add_argument("--dN-final", type=float, default=0.005)
    ap.add_argument("--transfer", type=float, default=0.05)
    ap.add_argument("--transfer-final", type=float, default=0.005)
    ap.add_argument("--blob-radius", type=float, default=6.0)
    ap.add_argument("--blob-radius-final", type=float, default=0.8)
    ap.add_argument("--topo-radius", type=float, default=2.5)
    ap.add_argument("--topo-radius-final", type=float, default=0.4)
    ap.add_argument("--blob-strength", type=float, default=2.0)
    ap.add_argument("--pair-alpha", type=float, default=0.8)
    ap.add_argument("--pair-alpha-final", type=float, default=0.08)
    ap.add_argument("--diff-t", type=float, default=1.0)
    ap.add_argument("--diff-t-final", type=float, default=0.05)
    ap.add_argument("--solve-every", type=int, default=0,
                    help="every N steps, replace each beam member's output "
                         "layer with the warm-started convex block solve")
    ap.add_argument("--bandit", action="store_true",
                    help="learn the move mix online: per-move-type EMA of "
                         "(parent loss - mutant loss), probability-matching "
                         "allocation with an exploration floor. --moves then "
                         "defines the allowed set; repeats and --moves-late "
                         "are ignored.")
    ap.add_argument("--bandit-eps", type=float, default=0.15)
    ap.add_argument("--bandit-beta", type=float, default=0.05)
    ap.add_argument("--policy", action="store_true",
                    help="contextual proposer for layer-0 transfers: sample "
                         "source/sink pixels from softmax over learned "
                         "combos of (weight, activity, Hebb corr) features, "
                         "trained online by REINFORCE on measured dloss")
    ap.add_argument("--policy-lr", type=float, default=0.05)
    ap.add_argument("--lattice", type=float, default=0.0,
                    help="weight lattice spacing: init snapped to the grid, "
                         "C/G become exact delta-token moves (use --moves "
                         "ACG; blob tilts D/F and func moves break the grid)")
    ap.add_argument("--write-noise", type=float, default=0.0,
                    help="analog device sim: an accepted mutant's row lands "
                         "as row*exp(sigma*xi); unwritten rows untouched")
    ap.add_argument("--read-noise", type=float, default=0.0,
                    help="analog device sim: scoring pre-activations get "
                         "+sigma*xi (disables selfcheck)")
    ap.add_argument("--T0", type=float, default=0.02)
    ap.add_argument("--T1", type=float, default=0.0005)
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--moves", default="ACDDFF")
    ap.add_argument("--moves-late", default=None)
    ap.add_argument("--selfcheck", type=int, default=3,
                    help="verify delta scoring against full forward for the "
                         "first N steps")
    ap.add_argument("--out", default="model_anneal_delta.npz")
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
    B, M = args.beam, args.mutants
    G = B * M  # mutants per step (parents scored from cache for free)
    C = B + G
    acts = [args.act, args.act]
    side = int(round(H ** 0.5))
    assert side * side == H, "hidden size must be a square for move F"
    pixel_d2 = grid_dist2(28, dev)
    hidden_d2 = grid_dist2(side, dev)

    # beam init
    P0 = torch.softmax(torch.randn(B, H, 785, generator=gen, device=dev) * 0.5,
                       dim=2)
    N0 = torch.zeros(B, H, 785, device=dev)
    P1 = torch.softmax(torch.randn(B, 10, H + 1, generator=gen, device=dev) * 0.5,
                       dim=2)
    N1 = torch.zeros(B, 10, H + 1, device=dev)
    if args.lattice:
        from train_backprop import quantize_rows
        P0 = torch.stack([quantize_rows(p, args.lattice) for p in P0])
        P1 = torch.stack([quantize_rows(p, args.lattice) for p in P1])
    n_params = count_params([P0[0], P1[0]], [N0[0], N1[0]])
    layer_w = torch.tensor([785.0 * H, (H + 1) * 10.0], device=dev)
    layer_w /= layer_w.sum()

    code_map = {"A": 0, "C": 1, "D": 2, "F": 3, "G": 4, "E": 5, "H": 6}
    pool0_t = torch.tensor([code_map[m] for m in args.moves], device=dev)
    pool1_t = (torch.tensor([code_map[m] for m in args.moves_late], device=dev)
               if args.moves_late else None)
    func_graph = FunctionalGraph(xtr[:512], args.act)
    all_codes = set(pool0_t.tolist()) | (set(pool1_t.tolist())
                                         if pool1_t is not None else set())
    uses_func = bool(all_codes & {5, 6})
    inv_code = {v: k for k, v in code_map.items()}
    if args.bandit:
        arms = torch.tensor(sorted(set(pool0_t.tolist())), device=dev)
        util = torch.zeros(len(arms), device=dev)
        arm_names = [inv_code[c] for c in arms.tolist()]
    theta_src = torch.zeros(3, device=dev)  # weight, activity, Hebb corr
    theta_snk = torch.zeros(3, device=dev)
    print(f"arch [784, {H}, 10] params={n_params:,} beam={B} mutants={M} "
          f"cands/step={C} batch={args.batch}->{args.batch_final or args.batch} "
          f"moves={args.moves}->{args.moves_late or args.moves} DELTA-EVAL",
          flush=True)

    best_acc, best_state = -1.0, None
    bfinal = args.batch_final or args.batch
    cum_flops = 0
    t0 = time.time()

    for step in range(args.steps):
        frac = step / max(1, args.steps - 1)
        sched = {
            "edits": max(1, round(geo(args.edits, args.edits_final, frac))),
            "dN": geo(args.dN, args.dN_final, frac),
            "transfer": geo(args.transfer, args.transfer_final, frac),
            "blob_amt": geo(args.blob_strength, args.blob_strength / 10, frac),
            "pair_alpha": geo(args.pair_alpha, args.pair_alpha_final, frac),
            "lattice": args.lattice,
        }
        rad_D = geo(args.blob_radius, args.blob_radius_final, frac)
        rad_F = geo(args.topo_radius, args.topo_radius_final, frac)
        T = geo(args.T0, args.T1, frac)
        bs = round(geo(args.batch, bfinal, frac))

        if uses_func and step % args.eval_every == 0:
            func_graph.refresh(P0[0], N0[0])

        if args.solve_every and step and step % args.solve_every == 0:
            sidx = torch.randint(0, len(xtr), (8192,), generator=gen,
                                 device=dev)
            for b in range(B):
                hb = hidden_acts(P0[b], N0[b], xtr[sidx], args.act)
                P1[b], N1[b] = solve_output(hb, ytr[sidx], iters=200,
                                            P1=P1[b], N1=N1[b])
            cum_flops += B * 200 * 2 * 8192 * (H + 1) * 10

        # ---- parent forward (the only full-price compute) ----
        bidx = torch.randint(0, len(xtr), (bs,), generator=gen, device=dev)
        xb, yb = xtr[bidx], ytr[bidx]
        a1 = torch.cat([xb, torch.ones(bs, 1, device=dev)], dim=1)  # (bs,785)
        W0, W1 = P0 - N0, P1 - N1
        z1 = torch.einsum("bk,phk->pbh", a1, W0)                    # (B,bs,H)
        if args.read_noise:
            z1 = z1 + args.read_noise * torch.randn_like(z1)
        h = apply_activation(z1, args.act)
        h1 = torch.cat([h, torch.ones(B, bs, 1, device=dev)], dim=2)
        zout = torch.einsum("pbk,ptk->pbt", h1, W1)                 # (B,bs,10)
        if args.read_noise:
            zout = zout + args.read_noise * torch.randn_like(zout)
        cum_flops += 2 * B * bs * (785 * H + (H + 1) * 10)

        # ---- sample mutant descriptors (all tensor ops, no syncs) ----
        pm = torch.arange(G, device=dev) % B                        # parent idx
        if args.bandit:
            up = (util - util.min()).clamp(min=0) + 1e-9
            probs_arm = (1 - args.bandit_eps) * up / up.sum() \
                + args.bandit_eps / len(arms)
            mv = arms[torch.multinomial(probs_arm, G, replacement=True,
                                        generator=gen)]
        else:
            mv = pool0_t[torch.randint(0, len(pool0_t), (G,), generator=gen,
                                       device=dev)]
            if pool1_t is not None:
                mv_late = pool1_t[torch.randint(0, len(pool1_t), (G,),
                                                generator=gen, device=dev)]
                use_late = torch.rand(G, generator=gen, device=dev) < frac
                mv = torch.where(use_late, mv_late, mv)
        lay = torch.multinomial(layer_w, G, replacement=True, generator=gen)
        lay = torch.where(mv == 2, torch.zeros_like(lay), lay)  # D -> layer 0
        lay = torch.where(mv >= 3, torch.ones_like(lay), lay)   # F/E/H -> layer 1
        lay = torch.where(mv == 4,  # G samples its layer
                          torch.multinomial(layer_w, G, replacement=True,
                                            generator=gen), lay)
        # kinds: 0=A, 1=C, 2=blob tilt (D/F), 3=pair (G), 4=func tilt (E),
        #        5=func pair (H)
        kind_map = torch.tensor([0, 1, 2, 2, 3, 4, 5], device=dev)
        kind = kind_map[mv]
        rows = torch.where(
            lay == 0,
            torch.randint(0, H, (G,), generator=gen, device=dev),
            torch.randint(0, 10, (G,), generator=gen, device=dev))

        losses = torch.empty(C, device=dev)
        losses[:B] = torch.nn.functional.cross_entropy(
            (zout * args.logit_scale).reshape(B * bs, 10),
            yb.repeat(B), reduction="none").view(B, bs).mean(dim=1)

        # dense per-layer stores for survivor materialization
        new_rows = {0: (torch.zeros(G, 785, device=dev),
                        torch.zeros(G, 785, device=dev)),
                    1: (torch.zeros(G, H + 1, device=dev),
                        torch.zeros(G, H + 1, device=dev))}
        flat_z1 = z1.permute(0, 2, 1).reshape(B * H, bs)
        flat_h = h.permute(0, 2, 1).reshape(B * H, bs)
        flat_W1c = W1.permute(0, 2, 1).reshape(B * (H + 1), 10)
        diff_t = geo(args.diff_t, args.diff_t_final, frac)
        policy_ctx = None
        for l in (0, 1):
            for kd in (0, 1, 2, 3, 4, 5):
                sel_t = ((lay == l) & (kind == kd)).nonzero().squeeze(1)
                if len(sel_t) == 0:
                    continue
                p, r = pm[sel_t], rows[sel_t]
                Pl, Nl = (P0, N0) if l == 0 else (P1, N1)
                sched["radius"] = rad_D if l == 0 else rad_F
                d2 = pixel_d2 if l == 0 else hidden_d2
                if kd >= 4:  # functional-graph moves (output rows only)
                    g = len(sel_t)
                    newP, newN = Pl[p, r].clone(), Nl[p, r]
                    c1 = torch.randint(0, H, (g,), generator=gen, device=dev)
                    m1 = func_graph.masks(c1, diff_t)
                    m1 = torch.cat([m1, torch.zeros(g, 1, device=dev)], dim=1)
                    if kd == 4:  # E: heat-kernel tilt
                        sign = torch.randint(0, 2, (g, 1), generator=gen,
                                             device=dev).to(newP.dtype) * 2 - 1
                        newP.mul_(torch.exp(sign * sched["blob_amt"] * m1))
                        newP.div_(newP.sum(dim=1, keepdim=True))
                    else:        # H: blob-pair transfer on the graph
                        c2 = torch.randint(0, H, (g,), generator=gen,
                                           device=dev)
                        m2 = func_graph.masks(c2, diff_t)
                        m2 = torch.cat([m2, torch.zeros(g, 1, device=dev)],
                                       dim=1)
                        take = newP * sched["pair_alpha"] * m1
                        tau = take.sum(dim=1, keepdim=True)
                        give = tau * m2 / (m2.sum(dim=1, keepdim=True) + 1e-12)
                        newP = newP - take + give
                elif args.policy and kd == 1 and l == 0:
                    # contextual transfer: learned source/sink distributions
                    g = len(sel_t)
                    Prow = Pl[p, r]                              # (g, 785)
                    hr = flat_h[p * H + r]                       # (g, bs)
                    f1 = Prow
                    f2 = a1.mean(dim=0).expand(g, -1)
                    f3 = torch.einsum("gb,bk->gk", hr, a1) / bs  # Hebb corr

                    def zs(f):
                        return ((f - f.mean(dim=1, keepdim=True))
                                / (f.std(dim=1, keepdim=True) + 1e-8))
                    F = torch.stack([zs(f1), zs(f2), zs(f3)], dim=2)
                    ls = (F @ theta_src).masked_fill(Prow <= 1e-12, -1e9)
                    pi_src = torch.softmax(ls, dim=1)
                    pi_snk = torch.softmax(F @ theta_snk, dim=1)
                    e = sched["edits"]
                    j = torch.multinomial(pi_src, e, replacement=True,
                                          generator=gen)
                    k2 = torch.multinomial(pi_snk, e, replacement=True,
                                           generator=gen)
                    newP = Prow.clone()
                    amt = torch.rand(g, e, generator=gen,
                                     device=dev) * sched["transfer"]
                    amt = torch.minimum(amt, newP.gather(1, j))
                    newP.scatter_add_(1, j, -amt)
                    newP.scatter_add_(1, k2, amt)
                    newP.clamp_(min=0)
                    newP.div_(newP.sum(dim=1, keepdim=True))
                    newN = Nl[p, r]
                    # REINFORCE score: f(sampled) - E_pi[f], per feature
                    j3 = j.unsqueeze(2).expand(-1, -1, 3)
                    k3 = k2.unsqueeze(2).expand(-1, -1, 3)
                    src_score = (F.gather(1, j3).mean(dim=1)
                                 - torch.einsum("gk,gkc->gc", pi_src, F))
                    snk_score = (F.gather(1, k3).mean(dim=1)
                                 - torch.einsum("gk,gkc->gc", pi_snk, F))
                    policy_ctx = (sel_t, src_score, snk_score)
                else:
                    mv_name = ("A", "C", "blob", "pair")[kd]
                    newP, newN = propose_rows(Pl[p, r], Nl[p, r], mv_name,
                                              sched, d2, gen)
                dW = (newP - newN) - (Pl[p, r] - Nl[p, r])          # (g, K)
                if l == 0:
                    dz = torch.einsum("gk,bk->gb", dW, a1)          # (g,bs)
                    znew = flat_z1[p * H + r]                       # (g,bs)
                    hnew = apply_activation(znew + dz, args.act)
                    dh = hnew - flat_h[p * H + r]                   # (g,bs)
                    w1col = flat_W1c[p * (H + 1) + r]               # (g,10)
                    zm = zout[p] + torch.einsum("gb,gt->gbt", dh, w1col)
                    cum_flops += 2 * len(sel_t) * bs * (785 + 1 + 10)
                else:
                    dzo = torch.einsum("gk,gbk->gb", dW, h1[p])     # (g,bs)
                    zm = zout[p].clone()
                    zm.scatter_add_(2, r.view(-1, 1, 1).expand(-1, bs, 1),
                                    dzo.unsqueeze(2))
                    cum_flops += 2 * len(sel_t) * bs * (H + 1)
                losses[B + sel_t] = torch.nn.functional.cross_entropy(
                    (zm * args.logit_scale).reshape(len(sel_t) * bs, 10),
                    yb.repeat(len(sel_t)), reduction="none"
                ).view(len(sel_t), bs).mean(dim=1)
                new_rows[l][0][sel_t] = newP
                new_rows[l][1][sel_t] = newN

        # ---- self-check: delta scores == full-forward scores ----
        if step < args.selfcheck and not args.read_noise:
            gi = G - 1
            l = lay[gi].item()
            r_ = rows[gi]
            npr, nnr = new_rows[l][0][gi], new_rows[l][1][gi]
            Pc = [P0[pm[gi]].clone(), P1[pm[gi]].clone()]
            Nc = [N0[pm[gi]].clone(), N1[pm[gi]].clone()]
            Pc[l][r_], Nc[l][r_] = npr, nnr
            af = xb
            for Pw, Nw, actn in zip(Pc, Nc, acts):
                on = torch.ones(af.shape[0], 1, device=dev)
                zf = torch.cat([af, on], dim=1) @ (Pw - Nw).T
                af = apply_activation(zf, actn)
            lf = torch.nn.functional.cross_entropy(
                zf * args.logit_scale, yb).item()
            ld = losses[B + gi].item()
            assert abs(lf - ld) < 1e-3 * max(1.0, abs(lf)), \
                f"delta mismatch {lf} vs {ld}"

        # ---- policy update (REINFORCE on measured dloss) ----
        if policy_ctx is not None:
            psel, src_score, snk_score = policy_ctx
            R = losses[pm[psel]] - losses[B + psel]
            Rt = (R - R.mean()) / (R.std() + 1e-8)
            theta_src += args.policy_lr * (Rt.unsqueeze(1) * src_score).mean(0)
            theta_snk += args.policy_lr * (Rt.unsqueeze(1) * snk_score).mean(0)
            theta_src.clamp_(-4, 4)
            theta_snk.clamp_(-4, 4)

        # ---- bandit update: reward = parent loss - mutant loss ----
        if args.bandit:
            impr = losses[pm] - losses[B:]
            for i in range(len(arms)):
                hit = mv == arms[i]
                if hit.any():
                    util[i] = ((1 - args.bandit_beta) * util[i]
                               + args.bandit_beta * impr[hit].mean())

        # ---- Boltzmann selection ----
        probs = torch.softmax(-losses / max(T, 1e-8), dim=0)
        surv = torch.multinomial(probs, B - 1, replacement=False, generator=gen)
        surv = torch.cat([losses.argmin().unsqueeze(0), surv])
        nP0, nN0 = [], []
        nP1, nN1 = [], []
        for s in surv.tolist():
            pi = s if s < B else pm[s - B].item()
            cP0, cN0 = P0[pi].clone(), N0[pi].clone()
            cP1, cN1 = P1[pi].clone(), N1[pi].clone()
            if s >= B:
                gi = s - B
                l = lay[gi].item()
                r_ = rows[gi].item()
                wP, wN = new_rows[l][0][gi], new_rows[l][1][gi]
                if args.write_noise:  # the device writes this row imprecisely
                    wP = wP * torch.exp(args.write_noise
                                        * torch.randn_like(wP))
                    wP = wP / wP.sum()
                    wN = (wN * torch.exp(args.write_noise
                                         * torch.randn_like(wN))).clamp(0, 1)
                if l == 0:
                    cP0[r_], cN0[r_] = wP, wN
                else:
                    cP1[r_], cN1[r_] = wP, wN
            nP0.append(cP0); nN0.append(cN0); nP1.append(cP1); nN1.append(cN1)
        P0, N0 = torch.stack(nP0), torch.stack(nN0)
        P1, N1 = torch.stack(nP1), torch.stack(nN1)

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            acc = evaluate([P0[0], P1[0]], [N0[0], N1[0]], acts, xval, yval)
            if acc > best_acc:
                best_acc = acc
                best_state = ([P0[0].clone(), P1[0].clone()],
                              [N0[0].clone(), N1[0].clone()])
            mix = ""
            if args.policy:
                mix += (" th_src=[" + ",".join(f"{v:+.2f}" for v in
                                               theta_src.tolist())
                        + "] th_snk=[" + ",".join(f"{v:+.2f}" for v in
                                                  theta_snk.tolist()) + "]")
            if args.bandit:
                up = (util - util.min()).clamp(min=0) + 1e-9
                pa = (1 - args.bandit_eps) * up / up.sum() \
                    + args.bandit_eps / len(arms)
                mix = " mix=" + ",".join(
                    f"{n}:{p:.2f}" for n, p in zip(arm_names, pa.tolist()))
            print(f"step {step+1:6d} T={T:.4f} bs={bs} "
                  f"loss={losses.min().item():.4f} val_acc={acc:.4f} "
                  f"best={best_acc:.4f} t={time.time()-t0:.0f}s "
                  f"~fwd_flops={cum_flops:.2e}{mix}", flush=True)

    bPs, bNs = best_state
    bPs = [(P.double() / P.double().sum(dim=1, keepdim=True)) for P in bPs]
    bNs = [N.double().clamp(0, 1) for N in bNs]
    problems = check_constraints(bPs, bNs)
    acc_te = evaluate(bPs, bNs, acts, xte.double(), yte)
    print(f"FINAL test_acc={acc_te:.4f} best_val={best_acc:.4f} "
          f"time={time.time()-t0:.0f}s total_fwd_flops={cum_flops:.2e} "
          f"constraints={'OK' if not problems else problems}")
    save_artifact(args.out, bPs, bNs, acts)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

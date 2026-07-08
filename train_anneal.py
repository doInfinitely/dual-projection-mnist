"""Simulated annealing + beam search trainer for the dual-projection
constrained net. No gradients anywhere.

Move types (all constraint-preserving by construction). Repeat a letter in
--moves to weight it, e.g. ACDDD gives D 3/5 of proposals:
  A "edge":     pick edges of N_l, add delta in {+d, -d, 0}, clamp to [0,1].
  B "row":      pick a neuron, perturb ALL its positive incoming edges in
                parallel (multiplicative log-normal noise), renormalize.
  C "transfer": pick two edges that project to the same neuron in P_l and
                move a delta from one to the other (row sum conserved).
  D "blob":     first-layer P rows are 28x28 images under a simplex budget;
                tilt a row's mass toward/away from a Gaussian blob whose
                radius anneals coarse -> fine.
  E "func":     diffusion blob on OUTPUT-layer P rows over a *functional*
                graph: hidden neurons whose activations correlate are
                neighbors; mask = heat kernel column exp(-tL)[:,j]; the graph
                is re-derived from the current best network every eval
                interval. No geometry, only adjacency.
  F "topo":     blob on output-layer P rows over a fixed 8x8 grid arrangement
                of the hidden neurons (imposed topology -> pressure toward a
                topographic map).

Blob modes: "mult" tilts row *= exp(+/- s * mask); "add" takes a convex step
row <- (1 -/+ a)row +/- a*blob_distribution (exact on the simplex for the
toward direction; away direction clamps and renormalizes).

Beam search: keep B states; each step spawn M mutants per state, score all
on a fresh minibatch (batch size optionally grows over the run to shrink the
selection noise floor), select survivors by Boltzmann sampling at annealed
temperature T; the best-ever state is kept as an elite.
"""
import argparse
import time
import torch
import numpy as np
from common import (load_mnist, apply_activation, beam_forward,
                    check_constraints, evaluate, save_artifact, count_params)


def init_beam(sizes, B, dev, gen):
    Ps, Ns = [], []
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        W = torch.randn(B, nout, nin + 1, generator=gen, device=dev) * 0.5
        Ps.append(torch.softmax(W, dim=2))
        # N@a can reach n_in while P@a <= 1; start N at zero and let moves grow it
        Ns.append(torch.zeros(B, nout, nin + 1, device=dev))
    return Ps, Ns


def grid_dist2(side, dev):
    """(side^2, side^2) squared distances between cells of a side x side grid."""
    yy, xx = torch.meshgrid(torch.arange(side, device=dev, dtype=torch.float32),
                            torch.arange(side, device=dev, dtype=torch.float32),
                            indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    return torch.cdist(pts, pts) ** 2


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
        h = apply_activation(a1 @ (P0 - N0).T, self.act)      # (probe, H)
        h = h - h.mean(dim=0)
        h = h / (h.norm(dim=0) + 1e-8)
        corr = (h.T @ h).clamp(min=0)                          # (H, H)
        corr.fill_diagonal_(0)
        H = corr.shape[0]
        topk = corr.topk(self.k, dim=1)
        A = torch.zeros_like(corr)
        A.scatter_(1, topk.indices, topk.values)
        A = torch.maximum(A, A.T)
        L = torch.diag(A.sum(dim=1)) - A
        lam, U = torch.linalg.eigh(L)
        self.lam, self.U = lam, U

    def masks(self, centers, t):
        """Heat-kernel columns exp(-tL)[:, j] for center nodes j, max-normalized."""
        cols = self.U[centers] * torch.exp(-t * self.lam)      # (len, H)
        m = cols @ self.U.T                                    # (len, H)
        m = m.clamp(min=0)
        return m / (m.max(dim=1, keepdim=True).values + 1e-12)


def tilt_rows(P, c, r, mask, mode, amount, gen):
    """Shift mass of P[c, r] toward/away from `mask` (values in [0,1], one
    column per non-constant input; the constant column is appended as 0)."""
    dev = P.device
    mask = torch.cat([mask, torch.zeros(len(c), 1, device=dev)], dim=1)
    sign = torch.randint(0, 2, (len(c), 1), generator=gen,
                         device=dev).to(P.dtype) * 2 - 1
    if mode == "mult":
        P[c, r] = P[c, r] * torch.exp(sign * amount * mask)
    else:  # additive mass injection: convex step toward the blob distribution
        bhat = mask / (mask.sum(dim=1, keepdim=True) + 1e-12)
        P[c, r] = (1 - sign * amount) * P[c, r] + sign * amount * bhat
        P[c, r] = P[c, r].clamp(min=0)
    P[c, r] = P[c, r] / P[c, r].sum(dim=1, keepdim=True)


def apply_moves(Ps, Ns, cand_idx, layer_weights, sched, gen, allowed,
                pixel_d2, hidden_d2, func_graph, allowed_late=None, frac=0.0):
    """Mutate candidates in place. Each candidate gets `edits` edits of ONE
    move type sampled from `allowed` (repeats weight the sampling). If
    `allowed_late` is given, each candidate draws its move from the late pool
    with probability `frac` — the move MIX anneals along with everything else."""
    dev = Ps[0].device
    C = len(cand_idx)
    L = len(Ps)
    edits = sched["edits"]
    allowed_t = torch.tensor(allowed, device=dev)
    move = allowed_t[torch.randint(0, len(allowed), (C,), generator=gen,
                                   device=dev)]
    if allowed_late is not None:
        late_t = torch.tensor(allowed_late, device=dev)
        late_move = late_t[torch.randint(0, len(allowed_late), (C,),
                                         generator=gen, device=dev)]
        use_late = torch.rand(C, generator=gen, device=dev) < frac
        move = torch.where(use_late, late_move, move)
    layer = torch.multinomial(layer_weights, C, replacement=True, generator=gen)
    layer[move == 3] = 0       # D acts on the pixel layer
    layer[(move == 4) | (move == 5)] = L - 1  # E/F act on the output layer

    def blob(sel, P, d2, radius):
        rows_per = max(1, edits // 8)
        c = sel.repeat_interleave(rows_per)
        r = torch.randint(0, P.shape[1], (len(c),), generator=gen, device=dev)
        ctr = torch.randint(0, d2.shape[0], (len(c),), generator=gen, device=dev)
        mask = torch.exp(-d2[ctr] / (2 * radius ** 2))
        tilt_rows(P, c, r, mask, sched["blob_mode"], sched["blob_amt"], gen)

    # --- move D: image-space blob on first-layer rows ---
    sel = cand_idx[move == 3]
    if len(sel):
        blob(sel, Ps[0], pixel_d2, sched["blob_radius"])

    # --- move F: fixed-grid blob on output-layer rows ---
    sel = cand_idx[move == 5]
    if len(sel) and hidden_d2 is not None:
        blob(sel, Ps[-1], hidden_d2, sched["topo_radius"])

    # --- move E: functional-graph diffusion blob on output-layer rows ---
    sel = cand_idx[move == 4]
    if len(sel) and func_graph.U is not None:
        P = Ps[-1]
        rows_per = max(1, edits // 8)
        c = sel.repeat_interleave(rows_per)
        r = torch.randint(0, P.shape[1], (len(c),), generator=gen, device=dev)
        ctr = torch.randint(0, P.shape[2] - 1, (len(c),), generator=gen,
                            device=dev)
        mask = func_graph.masks(ctr, sched["diff_t"])
        tilt_rows(P, c, r, mask, sched["blob_mode"], sched["blob_amt"], gen)

    for l in range(L):
        P, N = Ps[l], Ns[l]
        _, R, K = P.shape
        in_l = layer == l

        # --- move A: N-edge +delta/-delta/0 ---
        sel = cand_idx[in_l & (move == 0)]
        if len(sel):
            c = sel.repeat_interleave(edits)
            r = torch.randint(0, R, (len(c),), generator=gen, device=dev)
            k = torch.randint(0, K, (len(c),), generator=gen, device=dev)
            d = (torch.randint(-1, 2, (len(c),), generator=gen, device=dev)
                 .to(P.dtype)) * sched["dN"]
            N.index_put_((c, r, k), d, accumulate=True)
            N.clamp_(0, 1)

        # --- move B: perturb all positive edges into a neuron, renormalize ---
        sel = cand_idx[in_l & (move == 1)]
        if len(sel):
            rows_per = max(1, edits // 8)
            c = sel.repeat_interleave(rows_per)
            r = torch.randint(0, R, (len(c),), generator=gen, device=dev)
            noise = torch.exp(torch.randn(len(c), K, generator=gen, device=dev)
                              * sched["sigma"])
            P[c, r] = P[c, r] * noise
            P[c, r] = P[c, r] / P[c, r].sum(dim=1, keepdim=True)

        # --- move C: transfer delta between two edges into the same neuron ---
        sel = cand_idx[in_l & (move == 2)]
        if len(sel):
            c = sel.repeat_interleave(edits)
            r = torch.randint(0, R, (len(c),), generator=gen, device=dev)
            j = torch.randint(0, K, (len(c),), generator=gen, device=dev)
            k = torch.randint(0, K, (len(c),), generator=gen, device=dev)
            amt = torch.rand(len(c), generator=gen, device=dev) * sched["transfer"]
            amt = torch.minimum(amt, P[c, r, j])  # can't overdraw the source
            P.index_put_((c, r, j), -amt, accumulate=True)
            P.index_put_((c, r, k), amt, accumulate=True)
            # duplicate (c,r,j) collisions can overdraw; repair exactly
            P.clamp_(min=0)
            P[sel] = P[sel] / P[sel].sum(dim=2, keepdim=True)


def geo(a, b, frac):
    return a * (b / a) ** frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="*", default=[64])
    ap.add_argument("--act", default="relu")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--mutants", type=int, default=31)  # per beam member
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--batch-final", type=int, default=None,
                    help="grow scoring batch geometrically to this size; "
                         "shrinks the selection noise floor as T cools")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--edits", type=int, default=16)
    ap.add_argument("--edits-final", type=int, default=2)
    ap.add_argument("--dN", type=float, default=0.05)
    ap.add_argument("--dN-final", type=float, default=0.005)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--sigma-final", type=float, default=0.03)
    ap.add_argument("--transfer", type=float, default=0.05)
    ap.add_argument("--transfer-final", type=float, default=0.005)
    ap.add_argument("--blob-mode", choices=["mult", "add"], default="mult")
    ap.add_argument("--blob-radius", type=float, default=6.0)
    ap.add_argument("--blob-radius-final", type=float, default=0.8)
    ap.add_argument("--blob-strength", type=float, default=2.0,
                    help="mult-mode tilt exponent (annealed x10 down)")
    ap.add_argument("--blob-alpha", type=float, default=0.4,
                    help="add-mode convex step size (annealed x10 down)")
    ap.add_argument("--topo-radius", type=float, default=2.5)
    ap.add_argument("--topo-radius-final", type=float, default=0.4)
    ap.add_argument("--diff-t", type=float, default=1.0)
    ap.add_argument("--diff-t-final", type=float, default=0.05)
    ap.add_argument("--T0", type=float, default=0.1)
    ap.add_argument("--T1", type=float, default=0.001)
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--moves", default="ABC",
                    help="move letters; repeats weight sampling, e.g. ACDDD")
    ap.add_argument("--moves-late", default=None,
                    help="second move pool; sampling shifts from --moves to "
                         "this pool linearly over the run")
    ap.add_argument("--out", default="model_anneal.npz")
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

    sizes = [784] + args.hidden + [10]
    acts = [args.act] * (len(sizes) - 1)
    B, M = args.beam, args.mutants
    C = B * (M + 1)  # parents kept as candidates too (the "0 / no-op" choice)

    Ps, Ns = init_beam(sizes, B, dev, gen)
    n_params = count_params([p[0] for p in Ps], [n[0] for n in Ns])
    layer_weights = torch.tensor(
        [float(P.shape[1] * P.shape[2]) for P in Ps], device=dev)
    layer_weights /= layer_weights.sum()
    allowed = tuple("ABCDEF".index(m) for m in args.moves)
    allowed_late = (tuple("ABCDEF".index(m) for m in args.moves_late)
                    if args.moves_late else None)

    pixel_d2 = grid_dist2(28, dev)
    side = int(round(args.hidden[-1] ** 0.5))
    hidden_d2 = (grid_dist2(side, dev)
                 if side * side == args.hidden[-1] else None)
    func_graph = FunctionalGraph(xtr[:512], acts[0])

    print(f"arch {sizes} act={args.act} params={n_params:,} "
          f"beam={B} mutants/parent={M} candidates/step={C} batch={args.batch}"
          f"->{args.batch_final or args.batch} moves={args.moves} "
          f"blob_mode={args.blob_mode}", flush=True)

    best_acc, best_state = -1.0, None
    bfinal = args.batch_final or args.batch
    cum_flops = 0
    t0 = time.time()

    for step in range(args.steps):
        frac = step / max(1, args.steps - 1)
        blob_amt0 = (args.blob_strength if args.blob_mode == "mult"
                     else args.blob_alpha)
        sched = {
            "edits": max(1, round(geo(args.edits, args.edits_final, frac))),
            "dN": geo(args.dN, args.dN_final, frac),
            "sigma": geo(args.sigma, args.sigma_final, frac),
            "transfer": geo(args.transfer, args.transfer_final, frac),
            "blob_mode": args.blob_mode,
            "blob_radius": geo(args.blob_radius, args.blob_radius_final, frac),
            "blob_amt": geo(blob_amt0, blob_amt0 / 10, frac),
            "topo_radius": geo(args.topo_radius, args.topo_radius_final, frac),
            "diff_t": geo(args.diff_t, args.diff_t_final, frac),
        }
        T = geo(args.T0, args.T1, frac)
        bs = round(geo(args.batch, bfinal, frac))

        pools = allowed + (allowed_late or ())
        if 4 in pools and step % args.eval_every == 0:
            func_graph.refresh(Ps[0][0], Ns[0][0])

        # expand beam -> candidates (first of each group is the untouched parent)
        cPs = [P.repeat_interleave(M + 1, dim=0) for P in Ps]
        cNs = [N.repeat_interleave(M + 1, dim=0) for N in Ns]
        mutant_idx = torch.tensor(
            [i for i in range(C) if i % (M + 1) != 0], device=dev)
        apply_moves(cPs, cNs, mutant_idx, layer_weights, sched, gen, allowed,
                    pixel_d2, hidden_d2, func_graph,
                    allowed_late=allowed_late, frac=frac)

        # score on a fresh minibatch (same batch for all candidates)
        bidx = torch.randint(0, len(xtr), (bs,), generator=gen, device=dev)
        xb, yb = xtr[bidx], ytr[bidx]
        _, z = beam_forward(cPs, cNs, acts, xb, return_z=True)
        loss = torch.nn.functional.cross_entropy(
            (z * args.logit_scale).reshape(C * bs, 10),
            yb.repeat(C), reduction="none").view(C, bs).mean(dim=1)
        cum_flops += 2 * n_params * bs * C

        # Boltzmann selection at temperature T (annealed); greedy as T -> 0
        probs = torch.softmax(-loss / max(T, 1e-8), dim=0)
        surv = torch.multinomial(probs, B - 1, replacement=False, generator=gen)
        surv = torch.cat([loss.argmin().unsqueeze(0), surv])  # always keep best
        Ps = [cP[surv].clone() for cP in cPs]
        Ns = [cN[surv].clone() for cN in cNs]

        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            bi = loss[surv].argmin().item()
            one_P = [P[bi] for P in Ps]
            one_N = [N[bi] for N in Ns]
            acc = evaluate(one_P, one_N, acts, xval, yval)
            if acc > best_acc:
                best_acc = acc
                best_state = ([P.clone() for P in one_P],
                              [N.clone() for N in one_N])
            el = time.time() - t0
            print(f"step {step+1:6d} T={T:.4f} edits={sched['edits']:2d} bs={bs} "
                  f"loss={loss[surv].min().item():.4f} val_acc={acc:.4f} "
                  f"best={best_acc:.4f} t={el:.0f}s "
                  f"~fwd_flops={cum_flops:.2e}", flush=True)

    bPs, bNs = best_state
    bPs = [(P.double() / P.double().sum(dim=1, keepdim=True)) for P in bPs]
    bNs = [N.double().clamp(0, 1) for N in bNs]
    problems = check_constraints(bPs, bNs)
    acc_te = evaluate(bPs, bNs, acts, xte.double(), yte)
    total_time = time.time() - t0
    print(f"FINAL test_acc={acc_te:.4f} best_val={best_acc:.4f} "
          f"time={total_time:.0f}s total_fwd_flops={cum_flops:.2e} "
          f"constraints={'OK' if not problems else problems}")
    save_artifact(args.out, bPs, bNs, acts)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

"""Gradient-of-the-transfer trainer: mirror descent NATIVE to the constraint
geometry — no softmax/sigmoid reparameterization anywhere.

The idea (Remy's): the two-edge transfer move has a gradient — the loss
change per unit mass moved from edge j to edge k is g_k - g_j where
g = dL/dP[row]. Following that signal for ALL pairs at once, with the
multiplicative form that keeps you exactly on the simplex, is exponentiated
gradient / multiplicative weights:

    P[row] <- P[row] * exp(-eta * g)   then renormalize the row.

The heat kernel enters as a PRECONDITIONER: smooth g over the pixel grid
(g~ = g @ H(t), row-normalized kernel) with an annealed radius, so early
updates move mass between smooth regions (coarse resolution) and late
updates between individual pixels. N gets plain projected GD (clamp to
[0,1]). Constraints hold by construction at every step; the boundary
(sparse rows) is reachable without softmax saturation.
"""
import argparse
import time
import torch
import numpy as np
from common import (load_mnist, apply_activation, check_constraints,
                    evaluate, save_artifact, count_params)


def gauss_kernel(side, radius, dev):
    """(side^2, side^2) row-normalized Gaussian smoothing kernel; identity
    when radius ~ 0."""
    n = side * side
    if radius < 0.05:
        return torch.eye(n, device=dev)
    yy, xx = torch.meshgrid(torch.arange(side, device=dev, dtype=torch.float32),
                            torch.arange(side, device=dev, dtype=torch.float32),
                            indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    K = torch.exp(-torch.cdist(pts, pts) ** 2 / (2 * radius ** 2))
    return K / K.sum(dim=1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="*", default=[64])
    ap.add_argument("--act", default="relu")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--update", choices=["eg", "pfw", "topk", "sign"],
                    default="eg",
                    help="eg: exponentiated gradient (mirror descent); "
                         "pfw: pairwise Frank-Wolfe, one best transfer per "
                         "row per step; topk: k best transfers per row; "
                         "sign: fixed-delta signSGD on the native weights, "
                         "projected (clamp + row renorm)")
    ap.add_argument("--sign-delta", type=float, default=0.005)
    ap.add_argument("--sign-delta-final", type=float, default=None,
                    help="anneal the sign step geometrically to this value; "
                         "omit for a fixed delta")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.2,
                    help="pfw/topk mass budget per row per step (decayed)")
    ap.add_argument("--eta-p", type=float, default=1.0)
    ap.add_argument("--eta-n", type=float, default=0.01)
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--smooth-radius", type=float, default=0.0,
                    help="initial heat-kernel radius for gradient smoothing "
                         "on the pixel layer; anneals to 0 by mid-training")
    ap.add_argument("--write-noise", type=float, default=0.0,
                    help="analog device sim: every written weight lands as "
                         "w*exp(sigma*xi); mirror descent writes ALL weights "
                         "every step")
    ap.add_argument("--read-noise", type=float, default=0.0,
                    help="analog device sim: z += sigma*xi on every training "
                         "forward")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model_eg.npz")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    xtr_np, ytr_np, xte_np, yte_np = load_mnist()
    xval = torch.tensor(xtr_np[55000:], dtype=torch.float32, device=dev)
    yval = torch.tensor(ytr_np[55000:], device=dev)
    xtr = torch.tensor(xtr_np[:55000], dtype=torch.float32, device=dev)
    ytr = torch.tensor(ytr_np[:55000], device=dev)
    xte = torch.tensor(xte_np, dtype=torch.float32, device=dev)
    yte = torch.tensor(yte_np, device=dev)

    sizes = [784] + args.hidden + [10]
    acts = [args.act] * (len(sizes) - 1)
    Ps, Ns = [], []
    for nin, nout in zip(sizes[:-1], sizes[1:]):
        W = torch.randn(nout, nin + 1, device=dev) * 0.5
        Ps.append(torch.softmax(W, dim=1).requires_grad_())
        Ns.append(torch.zeros(nout, nin + 1, device=dev).requires_grad_())
    n_params = count_params(Ps, Ns)
    print(f"arch {sizes} act={args.act} params={n_params:,} eta_p={args.eta_p} "
          f"eta_n={args.eta_n} smooth={args.smooth_radius}", flush=True)

    n = len(xtr)
    steps_per_epoch = (n + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_epoch
    examples = 0
    best_val, best_state = -1.0, None
    K_cache = (None, None)
    t0 = time.time()

    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        tot_loss = 0.0
        for i in range(0, n, args.batch):
            gstep = epoch * steps_per_epoch + i // args.batch
            frac = gstep / max(1, total_steps - 1)
            # cosine decay for step sizes; smoothing radius anneals to 0 at 50%
            decay = 0.5 * (1 + np.cos(np.pi * frac))
            radius = max(0.0, args.smooth_radius * (1 - 2 * frac))
            rq = round(radius * 4) / 4
            if K_cache[0] != rq:
                K_cache = (rq, gauss_kernel(28, rq, dev))
            K = K_cache[1]

            idx = perm[i:i + args.batch]
            a = xtr[idx]
            zs = None
            for P, N, act in zip(Ps, Ns, acts):
                ones = torch.ones(a.shape[0], 1, device=dev)
                a1 = torch.cat([a, ones], dim=1)
                zs = a1 @ (P - N).T
                if args.read_noise:
                    zs = zs + args.read_noise * torch.randn_like(zs)
                a = apply_activation(zs, act)
            loss = torch.nn.functional.cross_entropy(
                zs * args.logit_scale, ytr[idx])
            for P, N in zip(Ps, Ns):
                if P.grad is not None:
                    P.grad = None
                if N.grad is not None:
                    N.grad = None
            loss.backward()
            tot_loss += loss.item() * len(idx)
            examples += len(idx)

            with torch.no_grad():
                for li, (P, N) in enumerate(zip(Ps, Ns)):
                    gP = P.grad
                    if li == 0 and rq > 0:
                        gP = gP.clone()
                        gP[:, :784] = gP[:, :784] @ K.T
                    if args.update == "sign":
                        # sign steps on the native weights; constraints by
                        # projection, magnitude carried by delta alone
                        # (gradient contributes 1 bit/weight)
                        sd = args.sign_delta
                        if args.sign_delta_final:
                            sd = sd * (args.sign_delta_final
                                       / args.sign_delta) ** frac
                        P.sub_(sd * gP.sign())
                        P.clamp_(min=0)
                        P.div_(P.sum(dim=1, keepdim=True))
                    elif args.update == "eg":
                        # exponentiated gradient on the simplex
                        P.mul_(torch.exp(-args.eta_p * decay * gP))
                        P.div_(P.sum(dim=1, keepdim=True))
                    else:
                        # (top-k) pairwise Frank-Wolfe: move mass from the
                        # k highest-gradient coordinates that HAVE mass to
                        # the k lowest-gradient coordinates. Exactly
                        # mass-conserving; support only shrinks/grows by
                        # what the transfers touch.
                        k = 1 if args.update == "pfw" else args.topk
                        k = min(k, P.shape[1] // 4)  # rows shorter than 4k: cap
                        g_src = gP.masked_fill(P <= 1e-12, float("-inf"))
                        src = g_src.topk(k, dim=1).indices
                        snk = gP.topk(k, dim=1, largest=False).indices
                        budget = args.gamma * decay / k
                        amt = torch.minimum(P.gather(1, src),
                                            torch.full_like(src, budget,
                                                            dtype=P.dtype))
                        P.scatter_add_(1, src, -amt)
                        P.scatter_add_(1, snk, amt)
                        P.clamp_(min=0)
                        P.div_(P.sum(dim=1, keepdim=True))
                    # projected GD in the box for N
                    if args.update == "sign":
                        sdn = args.sign_delta
                        if args.sign_delta_final:
                            sdn = sdn * (args.sign_delta_final
                                         / args.sign_delta) ** frac
                        N.sub_(sdn * N.grad.sign())
                    else:
                        N.sub_(args.eta_n * decay * N.grad)
                    N.clamp_(0, 1)
                    if args.write_noise:  # the device writes imprecisely
                        P.mul_(torch.exp(args.write_noise
                                         * torch.randn_like(P)))
                        P.div_(P.sum(dim=1, keepdim=True))
                        N.mul_(torch.exp(args.write_noise
                                         * torch.randn_like(N)))
                        N.clamp_(0, 1)

        with torch.no_grad():
            acc_val = evaluate(Ps, Ns, acts, xval, yval)
        if acc_val > best_val:
            best_val = acc_val
            best_state = ([P.detach().clone() for P in Ps],
                          [N.detach().clone() for N in Ns])
        print(f"epoch {epoch+1:3d} loss {tot_loss/n:.4f} val_acc {acc_val:.4f} "
              f"best={best_val:.4f} t={time.time()-t0:.1f}s "
              f"~flops={6*n_params*examples:.2e}", flush=True)

    Ps, Ns = best_state
    Ps = [(P.double() / P.double().sum(dim=1, keepdim=True)) for P in Ps]
    Ns = [N.double().clamp(0, 1) for N in Ns]
    problems = check_constraints(Ps, Ns)
    acc = evaluate(Ps, Ns, acts, xte.double(), yte)
    print(f"FINAL test_acc={acc:.4f} best_val={best_val:.4f} "
          f"time={time.time()-t0:.1f}s ~flops={6*n_params*examples:.2e} "
          f"constraints={'OK' if not problems else problems}")
    save_artifact(args.out, Ps, Ns, acts)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

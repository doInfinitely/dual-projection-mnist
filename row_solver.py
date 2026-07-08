"""Block-optimal output layer: the 'planner' move.

Given fixed hidden activations, choosing the ENTIRE output layer is a convex
problem (CE convex in logits, logits linear in weights, constraints are a
product of simplices and [0,1] boxes). So instead of nudging output weights
coordinate-wise, solve the block to (near-)optimality with mirror descent on
P rows + projected GD on N rows — every weight of every row coordinated
jointly, in one 'move'.

Static experiment: freeze each saved model's hidden layer, solve its readout,
measure the jump. Control: random convex hidden features + solved readout
(an extreme-learning-machine baseline) shows how much of annealed accuracy
was readout-fitting all along.
"""
import argparse
import torch
import numpy as np
from common import (load_mnist, apply_activation, check_constraints,
                    evaluate, count_params)


def hidden_acts(P0, N0, x, act="relu"):
    ones = torch.ones(len(x), 1, device=x.device)
    a1 = torch.cat([x, ones], dim=1)
    h = apply_activation(a1 @ (P0 - N0).T, act)
    return torch.cat([h, ones], dim=1)  # (n, H+1)


def solve_output(h1, y, n_classes=10, iters=400, eta_p=0.5, eta_n=0.05,
                 scale=30.0, P1=None, N1=None, gen=None):
    """Convex solve for the whole output layer given hidden features h1.
    Warm-startable from an existing (P1, N1)."""
    dev = h1.device
    K = h1.shape[1]
    if P1 is None:
        W = torch.randn(n_classes, K, device=dev, generator=gen) * 0.1
        P = torch.softmax(W, dim=1)
        N = torch.zeros(n_classes, K, device=dev)
    else:
        P, N = P1.clone(), N1.clone()
    n = len(h1)
    for it in range(iters):
        decay = 0.5 * (1 + np.cos(np.pi * it / iters))
        z = h1 @ (P - N).T                                # (n, 10)
        q = torch.softmax(z * scale, dim=1)
        q[torch.arange(n, device=dev), y] -= 1.0
        g = (q.T @ h1) * (scale / n)                      # dL/dW  (10, K)
        P = P * torch.exp(-eta_p * decay * g)             # EG on the simplex
        P = P / P.sum(dim=1, keepdim=True)
        N = (N + eta_n * decay * g).clamp(0, 1)           # PGD in the box
    return P, N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--solve-n", type=int, default=55000)
    args = ap.parse_args()
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev).manual_seed(0)

    xtr_np, ytr_np, xte_np, yte_np = load_mnist()
    xtr = torch.tensor(xtr_np[:args.solve_n], dtype=torch.float32, device=dev)
    ytr = torch.tensor(ytr_np[:args.solve_n], device=dev)
    xte = torch.tensor(xte_np, dtype=torch.float32, device=dev)
    yte = torch.tensor(yte_np, device=dev)

    models = ["model_composite.npz", "model_func.npz", "model_topo.npz",
              "model_delta.npz", "model_anneal_abcd.npz", "model_bp64.npz"]
    for path in models:
        try:
            d = np.load(path)
        except FileNotFoundError:
            continue
        act = str(d["activations"][0])
        P0 = torch.tensor(d["P0"], dtype=torch.float32, device=dev)
        N0 = torch.tensor(d["N0"], dtype=torch.float32, device=dev)
        P1 = torch.tensor(d["P1"], dtype=torch.float32, device=dev)
        N1 = torch.tensor(d["N1"], dtype=torch.float32, device=dev)
        before = evaluate([P0, P1], [N0, N1], [act, act], xte, yte)
        h1 = hidden_acts(P0, N0, xtr, act)
        sP, sN = solve_output(h1, ytr, iters=args.iters, gen=gen,
                              P1=P1, N1=N1)
        after = evaluate([P0, sP], [N0, sN], [act, act], xte, yte)
        ok = not check_constraints([P0.double(), sP.double()],
                                   [N0.double(), sN.double()])
        print(f"{path:28s} before={before:.4f} solved_readout={after:.4f} "
              f"delta={after-before:+.4f} constraints={'OK' if ok else 'FAIL'}",
              flush=True)

    # control: random convex features + solved readout (ELM-style)
    for seed in (0, 1):
        g2 = torch.Generator(device=dev).manual_seed(seed)
        W = torch.randn(64, 785, generator=g2, device=dev) * 0.5
        P0 = torch.softmax(W, dim=1)
        N0 = torch.zeros(64, 785, device=dev)
        h1 = hidden_acts(P0, N0, xtr)
        sP, sN = solve_output(h1, ytr, iters=args.iters, gen=g2)
        acc = evaluate([P0, sP], [N0, sN], ["relu", "relu"], xte, yte)
        print(f"random-features control (seed {seed}): solved_readout={acc:.4f}",
              flush=True)


if __name__ == "__main__":
    main()

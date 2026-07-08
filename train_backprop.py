"""Traditional baseline: backprop through a reparameterization that satisfies
the constraints by construction.
  P_l = softmax(W_l, dim=1)   -> nonneg, rows sum to 1
  N_l = sigmoid(V_l)          -> entries in (0,1)
Loss: cross-entropy on the final pre-activation z scaled by a constant
(scaling does not change the argmax; z is tiny because convex rows average)."""
import argparse
import time
import torch
import torch.nn as nn
import numpy as np
from common import (load_mnist, apply_activation, check_constraints,
                    evaluate, save_artifact, count_params)


def quantize_rows(P, delta):
    """Largest-remainder rounding to the delta-lattice, batched; each row
    still sums to exactly 1 (in integer token counts)."""
    units = round(1 / delta)
    scaled = P * units
    base = torch.floor(scaled)
    short = (units - base.sum(dim=1)).round().long()
    rem = scaled - base
    order = rem.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order,
                   torch.arange(P.shape[1], device=P.device).expand_as(order))
    return (base + (ranks < short.unsqueeze(1)).float()) / units


class ConstrainedMLP(nn.Module):
    def __init__(self, sizes, activations, quant=0.0):
        super().__init__()
        self.activations = activations
        self.quant = quant
        self.W = nn.ParameterList()
        self.V = nn.ParameterList()
        for nin, nout in zip(sizes[:-1], sizes[1:]):
            self.W.append(nn.Parameter(torch.randn(nout, nin + 1) * 0.5))
            # P@a <= 1 by construction but N@a can reach n_in, so N must start
            # near zero or every ReLU is dead: sigmoid(-8) ~= 3e-4
            self.V.append(nn.Parameter(torch.full((nout, nin + 1), -8.0)
                                       + torch.randn(nout, nin + 1) * 0.1))

    def constrained_weights(self):
        Ps = [torch.softmax(W, dim=1) for W in self.W]
        Ns = [torch.sigmoid(V) for V in self.V]
        if self.quant:
            # straight-through: quantized forward, continuous backward
            Ps = [P + (quantize_rows(P, self.quant) - P).detach() for P in Ps]
            Ns = [N + ((N / self.quant).round() * self.quant - N).detach()
                  for N in Ns]
        return Ps, Ns

    def forward(self, x):
        Ps, Ns = self.constrained_weights()
        a = x
        z = None
        for P, N, act in zip(Ps, Ns, self.activations):
            ones = torch.ones(a.shape[0], 1, dtype=a.dtype, device=a.device)
            a1 = torch.cat([a, ones], dim=1)
            z = a1 @ (P - N).T
            a = apply_activation(z, act)
        return a, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="*", default=[256])
    ap.add_argument("--act", default="relu")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--logit-scale", type=float, default=30.0)
    ap.add_argument("--quant", type=float, default=0.0,
                    help="weight lattice spacing; STE training")
    ap.add_argument("--l1-n", type=float, default=1e-3,
                    help="L1 penalty on N entries (decay on V would push "
                         "sigmoid(V) toward 0.5 and kill the net)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="model_backprop.npz")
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
    acts = [args.act] * (len(sizes) - 2) + [args.act]
    model = ConstrainedMLP(sizes, acts, quant=args.quant).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    Ps, Ns = model.constrained_weights()
    n_params = count_params(Ps, Ns)
    print(f"arch {sizes} act={args.act} params={n_params:,}", flush=True)

    n = len(xtr)
    examples_seen = 0
    updates = 0
    best_val, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        tot_loss = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            _, z = model(xtr[idx])
            loss = nn.functional.cross_entropy(z * args.logit_scale, ytr[idx])
            loss = loss + args.l1_n * sum(torch.sigmoid(V).mean()
                                          for V in model.V)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            examples_seen += len(idx)
            updates += 1
        sched.step()
        with torch.no_grad():
            Ps, Ns = model.constrained_weights()
            acc_val = evaluate(Ps, Ns, acts, xval, yval)
        if acc_val > best_val:
            best_val = acc_val
            best_state = ([P.detach().clone() for P in Ps],
                          [N.detach().clone() for N in Ns])
        elapsed = time.time() - t0
        flops = 6 * n_params * examples_seen  # ~2 FLOP/MAC x3 for fwd+bwd
        print(f"epoch {epoch+1:3d} loss {tot_loss/n:.4f} val_acc {acc_val:.4f} "
              f"best={best_val:.4f} t={elapsed:.1f}s examples={examples_seen:,} "
              f"updates={updates:,} ~flops={flops:.2e}", flush=True)

    with torch.no_grad():
        Ps, Ns = best_state
        # exact renormalization so row sums are 1 to float64 precision
        Ps = [(P.double() / P.double().sum(dim=1, keepdim=True)) for P in Ps]
        Ns = [N.double().clamp(0, 1) for N in Ns]
        if args.quant:  # snap the exported artifact exactly onto the lattice
            Ps = [quantize_rows(P, args.quant) for P in Ps]
            Ns = [(N / args.quant).round() * args.quant for N in Ns]
        problems = check_constraints(Ps, Ns)
        acc = evaluate(Ps, Ns, acts, xte.double(), yte)
    print(f"FINAL test_acc={acc:.4f} constraints={'OK' if not problems else problems}")
    save_artifact(args.out, Ps, Ns, acts)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

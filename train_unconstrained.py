"""Unconstrained twin of train_backprop.py: same data, same batch/epochs,
standard signed-weight MLP with Adam — the head-to-head control for 'do the
constraints make gradient descent faster or slower?'"""
import argparse
import time
import torch
import torch.nn as nn
from common import load_mnist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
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

    model = nn.Sequential(nn.Linear(784, args.hidden), nn.ReLU(),
                          nn.Linear(args.hidden, 10)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f"unconstrained MLP 784-{args.hidden}-10 params={n_params:,}",
          flush=True)

    n = len(xtr)
    best_val, best_te = -1.0, 0.0
    examples = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            loss = nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            examples += len(idx)
        sched.step()
        with torch.no_grad():
            acc_val = (model(xval).argmax(1) == yval).float().mean().item()
            if acc_val > best_val:
                best_val = acc_val
                best_te = (model(xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {epoch+1:3d} val_acc {acc_val:.4f} best={best_val:.4f} "
              f"t={time.time()-t0:.1f}s examples={examples:,} "
              f"~flops={6*n_params*examples:.2e}", flush=True)
    print(f"FINAL test_acc={best_te:.4f} best_val={best_val:.4f}")


if __name__ == "__main__":
    main()

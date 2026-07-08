"""How coarse can the weight lattice be and still represent a good solution?
Round the trained backprop model's weights to a delta-grid (largest-remainder
rounding keeps each P row summing to exactly 1 on-lattice) and measure test
accuracy vs delta."""
import numpy as np
import torch
from common import load_mnist, evaluate, check_constraints


def quantize_simplex_row(row, units):
    """Round a prob-vector to multiples of 1/units, preserving the exact sum,
    via largest remainder."""
    scaled = row * units
    base = np.floor(scaled)
    short = int(round(units - base.sum()))
    if short > 0:
        rem = scaled - base
        top = np.argsort(-rem)[:short]
        base[top] += 1
    return base / units


def main():
    _, _, xte, yte = load_mnist()
    xte = torch.tensor(xte, dtype=torch.float64)
    yte = torch.tensor(yte)
    d = np.load("model_bp64.npz")
    L = int(d["num_layers"])
    acts = [str(a) for a in d["activations"]]
    Ps = [d[f"P{i}"] for i in range(L)]
    Ns = [d[f"N{i}"] for i in range(L)]

    base = evaluate([torch.tensor(P) for P in Ps],
                    [torch.tensor(N) for N in Ns], acts, xte, yte)
    print(f"unquantized: test_acc={base:.4f}")
    for delta in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]:
        units = int(round(1 / delta))
        qPs, qNs = [], []
        for P, N in zip(Ps, Ns):
            qP = np.stack([quantize_simplex_row(r, units) for r in P])
            qN = np.round(N / delta) * delta
            qPs.append(torch.tensor(qP))
            qNs.append(torch.tensor(np.clip(qN, 0, 1)))
        problems = check_constraints(qPs, qNs)
        acc = evaluate(qPs, qNs, acts, xte, yte)
        states_per_edge = units + 1
        print(f"delta={delta:<6} lattice values/edge={states_per_edge:<5} "
              f"test_acc={acc:.4f} constraints={'OK' if not problems else problems}")


if __name__ == "__main__":
    main()

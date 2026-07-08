"""Shared code for the convex-weight dual-projection MNIST task.

Network semantics (pinned by the task spec):
  - x = pixels / 255.0 in [0,1]^784
  - At every layer, a constant 1.0 is appended to the layer input.
  - Layer l: z = P_l @ a - N_l @ a, with P_l, N_l >= 0, shape (n_l, n_{l-1}+1)
  - Constraints: rows of P_l sum to exactly 1; entries of N_l in [0,1].
  - Activations from {relu, clip, sigmoid, exp}, all mapping into [0,1] given z <= 1.
  - Prediction: argmax of the 10 output activations, ties -> lowest index.
"""
import gzip
import struct
import numpy as np
import torch

DATA_DIR = "/home/remy/Code/dual-projection-mnist/data"


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">HBB", f.read(4))
        ndim = magic[2]
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_mnist():
    xtr = _read_idx(f"{DATA_DIR}/train-images-idx3-ubyte.gz").reshape(-1, 784)
    ytr = _read_idx(f"{DATA_DIR}/train-labels-idx1-ubyte.gz")
    xte = _read_idx(f"{DATA_DIR}/t10k-images-idx3-ubyte.gz").reshape(-1, 784)
    yte = _read_idx(f"{DATA_DIR}/t10k-labels-idx1-ubyte.gz")
    return (xtr.astype(np.float64) / 255.0, ytr.astype(np.int64),
            xte.astype(np.float64) / 255.0, yte.astype(np.int64))


def apply_activation(z, name):
    if name == "relu":
        return torch.clamp(z, min=0)
    if name == "clip":
        return torch.clamp(z, 0, 1)
    if name == "sigmoid":
        return torch.sigmoid(z)
    if name == "exp":
        return torch.exp(z - 1)
    raise ValueError(name)


def forward(Ps, Ns, activations, x, return_z=False):
    """Reference forward pass. Ps/Ns: lists of (n_out, n_in+1) tensors.
    x: (batch, 784). Returns final activations (batch, 10)."""
    a = x
    z = None
    for P, N, act in zip(Ps, Ns, activations):
        ones = torch.ones(a.shape[0], 1, dtype=a.dtype, device=a.device)
        a1 = torch.cat([a, ones], dim=1)
        z = a1 @ (P - N).T
        a = apply_activation(z, act)
    return (a, z) if return_z else a


def beam_forward(Ps, Ns, activations, x, return_z=False):
    """Vectorized forward over a beam of candidate networks.
    Ps/Ns: lists of (C, n_out, n_in+1) tensors. x: (batch, n_in).
    Returns (C, batch, 10)."""
    C = Ps[0].shape[0]
    a = x.unsqueeze(0).expand(C, -1, -1)
    z = None
    for P, N, act in zip(Ps, Ns, activations):
        ones = torch.ones(C, a.shape[1], 1, dtype=a.dtype, device=a.device)
        a1 = torch.cat([a, ones], dim=2)
        z = torch.bmm(a1, (P - N).transpose(1, 2))
        a = apply_activation(z, act)
    return (a, z) if return_z else a


def check_constraints(Ps, Ns, tol_neg=1e-12, tol_sum=1e-6, tol_n=1e-9):
    """Structural gates from the task spec. Returns list of violation strings."""
    problems = []
    for i, (P, N) in enumerate(zip(Ps, Ns)):
        P = P.detach().cpu().double()
        N = N.detach().cpu().double()
        if P.min().item() < -tol_neg:
            problems.append(f"layer {i}: P has negative entry {P.min().item()}")
        if N.min().item() < -tol_neg:
            problems.append(f"layer {i}: N has negative entry {N.min().item()}")
        if N.max().item() > 1 + tol_n:
            problems.append(f"layer {i}: N entry exceeds 1: {N.max().item()}")
        rs = P.sum(dim=1)
        err = (rs - 1).abs().max().item()
        if err > tol_sum:
            problems.append(f"layer {i}: P row-sum off by {err}")
    return problems


@torch.no_grad()
def evaluate(Ps, Ns, activations, x, y, batch=4096):
    correct = 0
    for i in range(0, len(x), batch):
        out = forward(Ps, Ns, activations, x[i:i + batch])
        pred = out.argmax(dim=1)  # torch argmax returns first (lowest) index on ties
        correct += (pred == y[i:i + batch]).sum().item()
    return correct / len(x)


def save_artifact(path, Ps, Ns, activations):
    arrs = {"num_layers": np.array(len(Ps)),
            "activations": np.array(activations)}
    for i, (P, N) in enumerate(zip(Ps, Ns)):
        arrs[f"P{i}"] = P.detach().cpu().double().numpy()
        arrs[f"N{i}"] = N.detach().cpu().double().numpy()
    np.savez(path, **arrs)


def count_params(Ps, Ns):
    return sum(P.numel() + N.numel() for P, N in zip(Ps, Ns))

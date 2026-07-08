"""Render first-layer P rows as 28x28 filter grids: does the blob move (D)
produce spatially coherent receptive fields where transfer-only search doesn't?"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("model_bp64.npz", "backprop (reparam)"),
          ("model_anneal_abcd.npz", "anneal ABCD (blob)"),
          ("model_topo.npz", "anneal + 8x8 hidden grid"),
          ("model_func.npz", "anneal + functional graph")]

fig, axes = plt.subplots(1, len(MODELS), figsize=(4.2 * len(MODELS), 4.6),
                         dpi=150)
fig.patch.set_facecolor("#fcfcfb")
for ax, (path, title) in zip(axes, MODELS):
    P0 = np.load(path)["P0"][:, :784]  # drop the constant column
    grid = np.ones((8 * 29 + 1, 8 * 29 + 1)) * np.nan
    for i in range(64):
        r, c = divmod(i, 8)
        f = P0[i].reshape(28, 28)
        f = f / (f.max() + 1e-12)
        grid[1 + r * 29:1 + r * 29 + 28, 1 + c * 29:1 + c * 29 + 28] = f
    ax.imshow(grid, cmap="gray_r", interpolation="nearest")
    ax.set_title(title, fontsize=11, color="#0b0b0b", loc="left", pad=8)
    ax.axis("off")
fig.suptitle("First-layer positive weights (each tile: one neuron's P row, "
             "row-max normalized)", fontsize=10, color="#52514e", y=0.02)
fig.tight_layout()
fig.savefig("filters.png", facecolor="#fcfcfb", bbox_inches="tight")
print("wrote filters.png")

"""Print-quality figures for the session report: 3D network render,
quantization crossover curve, analog-noise sweep curve."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

INK, INK2, MUT = "#0b0b0b", "#52514e", "#898781"
EXC, INH = "#2a78d6", "#d94040"
SURF = "#fcfcfb"


# ---------- 3D network render ----------
def net3d(ax, path, title, k_in=14, k_out=22):
    d = np.load(path)
    W0 = (d["P0"] - d["N0"])[:, :784]
    W1 = (d["P1"] - d["N1"])[:, :64]
    segs, cols, lws = [], [], []

    def pin(j):
        return ((j % 28 - 13.5) / 13.5 * 1.1, -1.5, -(j // 28 - 13.5) / 13.5 * 1.1)

    def phid(h):
        return ((h % 8 - 3.5) / 3.5 * .6, 0, -(h // 8 - 3.5) / 3.5 * .6)

    def pout(o):
        return ((o - 4.5) / 4.5 * .9, 1.5, 0)

    wmax = max(np.abs(W0).max(), np.abs(W1).max())
    for h in range(64):
        for j in np.argsort(-np.abs(W0[h]))[:k_in]:
            w = W0[h, j]
            m = abs(w) / wmax
            segs.append([pin(j), phid(h)])
            c = EXC if w >= 0 else INH
            cols.append(matplotlib.colors.to_rgba(c, 0.05 + 0.75 * m ** .65))
            lws.append(0.3 + 1.8 * m)
    for o in range(10):
        for j in np.argsort(-np.abs(W1[o]))[:k_out]:
            w = W1[o, j]
            m = abs(w) / wmax
            segs.append([phid(j), pout(o)])
            c = EXC if w >= 0 else INH
            cols.append(matplotlib.colors.to_rgba(c, 0.07 + 0.8 * m ** .65))
            lws.append(0.3 + 2.0 * m)
    ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=lws))
    hx = [phid(h) for h in range(64)]
    ax.scatter(*zip(*hx), s=8, c="#444", depthshade=False)
    ox = [pout(o) for o in range(10)]
    ax.scatter(*zip(*ox), s=26, c="#eda100", depthshade=False, zorder=5)
    for o in range(10):
        p = pout(o)
        ax.text(p[0], p[1] + .12, p[2] + .12, str(o), fontsize=7, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_axis_off()
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.6, 1.6); ax.set_zlim(-1.2, 1.2)
    ax.view_init(elev=16, azim=-58)


fig = plt.figure(figsize=(11, 5.2), dpi=170)
fig.patch.set_facecolor(SURF)
for i, (path, title) in enumerate(
        [("model_bp64.npz", "backprop (97.2%)"),
         ("model_func.npz", "annealed, functional-graph moves (91.4%)")]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    ax.set_facecolor(SURF)
    net3d(ax, path, title)
fig.suptitle("W = P − N: blue net-excitatory, red net-inhibitory; "
             "input plane → hidden 8×8 → outputs", fontsize=9, color=INK2,
             y=0.04)
fig.tight_layout()
fig.savefig("render_3d.png", facecolor=SURF, bbox_inches="tight")
print("wrote render_3d.png")

# ---------- quantization crossover ----------
levels = [1001, 51, 21, 11, 6, 3]
ste = [97.18, 96.89, 96.75, 95.35, 94.30, 84.45]
lat = [87.4, 89.96, 90.78, 88.81, 84.89, 38.38]
fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=170)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
ax.semilogx(levels, ste, "-o", color=EXC, lw=2, ms=5, label="gradient (STE)")
ax.semilogx(levels, lat, "-o", color="#eda100", lw=2, ms=5,
            label="lattice annealer")
ax.axvspan(15, 30, color=EXC, alpha=0.05)
ax.annotate("annealer sweet spot\n(21 levels: 90.8%)", (21, 90.8),
            textcoords="offset points", xytext=(10, -42), fontsize=8,
            color=INK2)
ax.set_xlabel("weight levels per edge (log)", fontsize=9, color=INK2)
ax.set_ylabel("test accuracy (%)", fontsize=9, color=INK2)
ax.set_title("Quantization: helps annealing, barely dents STE gradients",
             fontsize=10, color=INK, loc="left")
ax.invert_xaxis()
ax.grid(True, color="#e1e0d9", lw=1); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(colors=MUT, labelsize=8)
ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
fig.tight_layout()
fig.savefig("quant_curve.png", facecolor=SURF, bbox_inches="tight")
print("wrote quant_curve.png")

# ---------- analog write-noise sweep ----------
sw = [0, 0.05, 0.1, 0.2, 0.4]
grad = [93.95, 91.49, 85.77, 48.59, 31.87]
sign = [91.31, 90.47, 86.60, 51.88, 17.65]
ann = [66.31, 60.40, 54.51, 39.54, 31.37]
fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=170)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
ax.plot(sw, grad, "-o", color=EXC, lw=2, ms=5, label="mirror descent")
ax.plot(sw, sign, "-o", color="#1baf7a", lw=2, ms=5,
        label="signSGD, δ=10⁻⁴ (Remy's hybrid)")
ax.plot(sw, ann, "-o", color="#eda100", lw=2, ms=5, label="lattice annealer")
ax.annotate("sign hybrid overtakes\nfull gradients", (0.1, 86.6),
            textcoords="offset points", xytext=(12, 10), fontsize=8,
            color=INK2)
ax.set_xlabel("write-noise σ (read noise fixed at 0.05)", fontsize=9,
              color=INK2)
ax.set_ylabel("test accuracy (%)", fontsize=9, color=INK2)
ax.set_title("Analog device sim: each method fails when its channel's "
             "precision assumption breaks", fontsize=10, color=INK,
             loc="left")
ax.grid(True, color="#e1e0d9", lw=1); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(colors=MUT, labelsize=8)
ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
fig.tight_layout()
fig.savefig("noise_curve.png", facecolor=SURF, bbox_inches="tight")
print("wrote noise_curve.png")

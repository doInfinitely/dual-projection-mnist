"""Parse training logs and render the accuracy-vs-compute comparison chart."""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIGHT = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
             grid="#e1e0d9", axis="#c3c2b7")
SLOT = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]


def parse_bp(path):
    flops, acc = [], []
    for line in open(path):
        m = re.search(r"best=([\d.]+) .*~flops=([\d.e+]+)", line)
        if m:
            acc.append(float(m.group(1)))
            flops.append(float(m.group(2)))
    final = re.search(r"FINAL test_acc=([\d.]+)", open(path).read())
    return flops, acc, float(final.group(1)) if final else None


def parse_an(path):
    flops, acc, steps = [], [], []
    for line in open(path):
        m = re.search(r"step\s+(\d+) .*best=([\d.]+) .*~fwd_flops=([\d.e+]+)",
                      line)
        if m:
            steps.append(int(m.group(1)))
            acc.append(float(m.group(2)))
            flops.append(float(m.group(3)))
    txt = open(path).read()
    final = re.search(r"FINAL test_acc=([\d.]+)", txt)
    tm = re.search(r"time=(\d+)s", txt)
    return steps, flops, acc, (float(final.group(1)) if final else None), \
        (int(tm.group(1)) if tm else None)


def style_ax(ax, title):
    ax.set_facecolor(LIGHT["surface"])
    ax.set_title(title, color=LIGHT["ink"], fontsize=11, loc="left", pad=10)
    ax.grid(True, color=LIGHT["grid"], linewidth=1, alpha=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LIGHT["axis"])
    ax.tick_params(colors=LIGHT["muted"], labelsize=9)


def main():
    bp64 = parse_bp("bp64.log")
    bp256 = parse_bp("bp256.log")
    an_main = parse_an("anneal_main.log")
    an_abcd = parse_an("anneal_abcd.log")
    an_func = parse_an("anneal_func.log")
    an_delta = parse_an("anneal_delta.log")
    abl = {name: parse_an(f"anneal_{name}.log")
           for name in ["A", "BC", "AB", "AC"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)
    fig.patch.set_facecolor(LIGHT["surface"])

    # ---- panel 1: accuracy vs training FLOPs (log x) ----
    ax1.semilogx(bp64[0], bp64[1], color=SLOT[0], lw=2,
                 solid_joinstyle="round", label="backprop H=64")
    ax1.semilogx(bp256[0], bp256[1], color=SLOT[1], lw=2,
                 solid_joinstyle="round", label="backprop H=256")
    ax1.semilogx(an_main[1], an_main[2], color=SLOT[2], lw=2,
                 solid_joinstyle="round", label="anneal ABC")
    ax1.semilogx(an_abcd[1], an_abcd[2], color=SLOT[3], lw=2,
                 solid_joinstyle="round", label="anneal ABCD (blob)")
    ax1.semilogx(an_func[1], an_func[2], color=SLOT[4], lw=2,
                 solid_joinstyle="round", label="anneal func-graph")
    ax1.semilogx(an_delta[1], an_delta[2], color=SLOT[5], lw=2,
                 solid_joinstyle="round", label="anneal delta-eval")
    for xs, ys, c, off in [(bp64[0], bp64[1], SLOT[0], (6, -14)),
                           (bp256[0], bp256[1], SLOT[1], (6, 6)),
                           (an_main[1], an_main[2], SLOT[2], (6, -14)),
                           (an_abcd[1], an_abcd[2], SLOT[3], (6, 6)),
                           (an_func[1], an_func[2], SLOT[4], (6, 6)),
                           (an_delta[1], an_delta[2], SLOT[5], (6, -14))]:
        ax1.scatter([xs[-1]], [ys[-1]], s=64, color=c, zorder=5,
                    edgecolors=LIGHT["surface"], linewidths=2)
        ax1.annotate(f"{ys[-1]:.1%}", (xs[-1], ys[-1]),
                     textcoords="offset points", xytext=off,
                     color=LIGHT["ink2"], fontsize=9)
    ax1.set_xlabel("training compute (FLOPs, log scale)", color=LIGHT["ink2"],
                   fontsize=9.5)
    ax1.set_ylabel("held-out accuracy", color=LIGHT["ink2"], fontsize=9.5)
    ax1.set_ylim(0, 1.0)
    ax1.set_xlim(right=ax1.get_xlim()[1] * 30)  # room for end labels
    style_ax(ax1, "Constrained MNIST: accuracy vs training compute")
    ax1.legend(loc="lower right", frameon=False, fontsize=9,
               labelcolor=LIGHT["ink2"])

    # ---- panel 2: move-type ablations, accuracy vs step ----
    order = [("AC", "A+C (edges + transfer)", SLOT[0]),
             ("BC", "B+C (no N edits)", SLOT[1]),
             ("AB", "A+B (no transfer)", SLOT[2]),
             ("A", "A only (N edges only)", SLOT[3])]
    for key, label, color in order:
        steps, _, acc, _, _ = abl[key]
        ax2.plot(steps, acc, color=color, lw=2, label=label)
    ax2.set_xlabel("annealing step", color=LIGHT["ink2"], fontsize=9.5)
    ax2.set_ylabel("held-out accuracy", color=LIGHT["ink2"], fontsize=9.5)
    ax2.set_ylim(0, 1.0)
    style_ax(ax2, "Move-type ablation (30k steps, fixed 256 batch)")
    ax2.legend(loc="lower right", frameon=False, fontsize=9,
               labelcolor=LIGHT["ink2"])

    fig.tight_layout()
    fig.savefig("comparison.png", facecolor=LIGHT["surface"],
                bbox_inches="tight")
    print("wrote comparison.png")

    print("\n=== summary ===")
    print(f"backprop H=64 : final test {bp64[2]:.4f}  flops {bp64[0][-1]:.2e}")
    print(f"backprop H=256: final test {bp256[2]:.4f}  flops {bp256[0][-1]:.2e}")
    print(f"anneal ABC    : final test {an_main[3]}  flops {an_main[1][-1]:.2e} "
          f"time {an_main[4]}s")
    print(f"anneal ABCD   : final test {an_abcd[3]}  flops {an_abcd[1][-1]:.2e} "
          f"time {an_abcd[4]}s")
    for k in abl:
        print(f"anneal {k:3s}    : final test {abl[k][3]}  "
              f"best_val {max(abl[k][2]):.4f}")


if __name__ == "__main__":
    main()

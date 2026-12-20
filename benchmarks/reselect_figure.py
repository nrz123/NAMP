"""用已核验的逐种子配对差绘制置信区间，单位为百分点。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "portability171"


def rows(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw():
    ink = "#18334c"
    muted = "#4b6376"
    teal = "#00796c"
    rust = "#bc5025"
    pairs = rows("paired")
    n = rows("offline_summary")[0]["n"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    fig.subplots_adjust(left=0.215, right=0.97, bottom=0.245, top=0.72, wspace=0.14)
    fig.text(
        0.036,
        0.89,
        "R171    |    Paired changes under the same prediction cap",
        fontsize=16,
        fontweight="bold",
        color=ink,
    )
    labels = [
        "C vs B    Reselect suffix",
        "D vs C    Add a rival",
        "D vs A    Both vs baseline",
    ]
    for ax, metric, title in (
        (a, "hit", f"Optimal action   /   {n} decisions"),
        (b, "success", "Task completion   /   64 runs per arm"),
    ):
        ax.set_title(title, loc="left", pad=10, fontsize=12, color=ink, fontweight="bold")
        ax.set_ylim(-0.48, 2.7)
        ax.set_xlim(-26, 26)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xticklabels(["−20", "−10", "0", "+10", "+20"])
        ax.set_yticks([2, 1, 0], labels if ax is a else [""] * 3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=muted)
        ax.grid(axis="x", color="#e5edf1")
        ax.axvline(0, color="#8698a6", lw=1.1, ls="--")
        for y, key in zip((2, 1, 0), ("C-B", "D-C", "D-A"), strict=True):
            r = next(r for r in pairs if r["contrast"] == key and r["metric"] == metric)
            v, lo, hi = [100 * float(r[k]) for k in ("d", "lo", "hi")]
            assert lo >= -26 and hi <= 26
            color = rust if v < 0 else teal
            ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round")
            ax.scatter(v, y, s=73, edgecolors="white", linewidth=1, zorder=3, color=color)
            ax.text(
                v,
                y + 0.18,
                f"{v:+.2f}",
                ha="center",
                color=color,
                fontsize=10,
                fontweight="bold",
            )
    fig.text(
        0.036,
        0.067,
        "Percentage points    •    First arm minus second arm    •    95% paired bootstrap intervals over 32 seeds",
        color=muted,
        fontsize=10,
    )
    fig.savefig(ROOT / "paired.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()

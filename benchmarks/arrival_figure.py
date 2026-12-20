"""R167 配对状态时域和独立闭环任务的分组统计。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability167"


def data(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw():
    groups = "ABCD"
    labels = ["A   Uniform", "B   Exact root", "C   Arrivals", "D   Half mixture"]
    ink, main, accent, gray = "#173752", "#00746c", "#bd4f23", "#e9eff3"
    rows = [r for r in data("details") if r["group"] == "matched"]
    assert [r["arm"] for r in rows] == list(groups)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 4.55), gridspec_kw={"width_ratios": [1.1, 1]}
    )
    fig.subplots_adjust(left=0.15, right=0.965, top=0.74, bottom=0.22, wspace=0.27)
    fig.text(
        0.035,
        0.91,
        "R167    |    Source sampling and inventory control",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    for ax in left, right:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.set_axisbelow(True)
    y = np.arange(4)
    left.set_title(
        "L3 replay length in matched decisions",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=13,
    )
    for dx, k, label, c in [
        (-0.16, "direct", "Supported", main),
        (0.16, "aligned", "Source cell aligned", accent),
    ]:
        bars = left.barh(y + dx, [float(r[k]) for r in rows], height=0.27, label=label, color=c)
        left.bar_label(bars, fmt="%.2f", padding=4, color=ink, fontsize=9)
    left.set_xlim(0, 5.6)
    left.set_yticks(y, labels)
    left.invert_yaxis()
    left.grid(axis="x", color=gray)
    left.legend(
        loc="lower left", bbox_to_anchor=(-0.04, -0.35), frameon=False, ncol=2, labelcolor=ink
    )
    right.set_title(
        "Completed 24 steps within call budget",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=13,
    )
    caps = data("caps")
    success = data("paired")
    grid = np.array(
        [
            [int(r["success"]) for r in caps if r["arm"] == a] + [int(success[i]["success"])]
            for i, a in enumerate(groups)
        ]
    )
    for i, j in np.ndindex(grid.shape):
        n = grid[i, j]
        color = plt.cm.BuGn(0.3 + 0.59 * n / max(1, grid.max())) if n else gray
        right.add_patch(plt.Rectangle((j - 0.48, i - 0.42), 0.96, 0.84, facecolor=color))
        right.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            color="white" if n and n >= 0.5 * grid.max() else ink,
            weight="bold",
        )
    right.set(xlim=(-0.5, 4.5), ylim=(3.5, -0.5))
    right.set_yticks(y, list(groups))
    right.set_xticks(range(5), ["8k", "10k", "12k", "16k", "Open"])
    right.set_xlabel("Episode cap   •   64 runs per arm", color=ink, labelpad=13)
    fig.savefig(ROOT / "arrival.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()

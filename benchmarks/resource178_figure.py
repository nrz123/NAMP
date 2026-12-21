"""Recreate the comparison from the verified summary tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1] / "portability178"


def load(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8") as f:
        return {r["arm"]: r for r in csv.DictReader(f)}


def main(folder=ROOT):
    same = load(folder, "same")
    runs = load(folder, "summary")
    ink, muted, rule = "#193552", "#526981", "#d9e3ed"
    palette = ["#365d98", "#008277", "#be5c22"]
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": ink,
            "axes.titlecolor": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.subplots_adjust(left=0.055, right=0.977, top=0.8, bottom=0.18, wspace=0.22, hspace=0.50)
    fig.text(
        0.028,
        0.922,
        "NAMP  /  R178     Coarse search and decision quality",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.029,
        0.875,
        f"Identical history at decision 8  ·  {same['A12']['n']} paired branches per setting                       Closed loop  ·  {runs['A12']['n']} trials per setting",
        color=muted,
        fontsize=11.5,
    )
    fig.legend(
        handles=[
            Line2D(
                [], [], marker=m, color=c, linestyle="none", markersize=7, label=f"Depth {d}"
            )
            for d, m, c in zip((12, 24, 48), "os^", palette, strict=True)
        ],
        loc="upper right",
        bbox_to_anchor=(0.981, 0.974),
        frameon=False,
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.3,
    )
    charts = [
        (same, "l3_raw", "L3 graph depth", 1),
        (same, "l3_aligned", "L3 verified steps¹", 1),
        (same, "u", "Unassigned mass (%)", 100),
        (same, "hit", "Optimal action (%)", 100),
        (runs, "success", "24-step success (%)", 100),
        (runs, "cpu", "CPU seconds / decision", 1),
    ]
    for ax, (source, key, title, mult) in zip(axes.flat, charts, strict=True):
        ax.set_title(title, loc="left", weight="bold", pad=12, fontsize=12)
        top = 0
        for delta, d, marker, color in zip(
            (-0.19, 0, 0.19), (12, 24, 48), "os^", palette, strict=True
        ):
            ys = [float(source[a + str(d)][key]) * mult for a in "ABCDE"]
            top = max(top, *ys)
            ax.scatter(np.arange(5) + delta, ys, marker=marker, s=51, color=color, zorder=3)
        ax.set_xticks(np.arange(5), list("ABCDE"))
        ax.set_xlim(-0.58, 4.58)
        ax.set_ylim(0, 105 if key == "u" else top * 1.14)
        ax.grid(axis="y", color=rule, linewidth=0.8)
        ax.tick_params(length=0, pad=6)
    fig.text(
        0.028,
        0.091,
        "Added grid points per build (L1 / L2 / L3)       A   4 / 4 / 4          B   8 / 8 / 8          C   8 / 16 / 32          D   16 / 32 / 64          E   4 / 8 / 64",
        fontsize=10.6,
        weight="bold",
    )
    fig.text(
        0.028,
        0.043,
        "¹ Consecutive nominal transitions with matching projected edges and fine source cells. The first four panels use the same decision states. CPU includes audit work.",
        fontsize=9.8,
        color=muted,
    )
    fig.savefig(folder / "audit.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()

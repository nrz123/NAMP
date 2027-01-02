"""Reproduce the paired outcomes and first full-search distributions."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from benchmarks.flight250_effects import read

INK = "#142e44"
PURPLE = "#6a5a9c"
GREEN = "#00766c"
GREY = "#566778"


def plot(folder, output):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#bac9d0",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "svg.hashsalt": "flight253",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(13.6, 5.75))
    fig.text(0.045, 0.908, "Flight planning under wind disturbances", size=19, weight="bold")
    first = read(folder, "first")
    tests = {r["reference"]: r for r in read(folder, "contrasts") if r["scope"] == "all"}
    fig.text(
        0.045,
        0.847,
        f"{tests['R252']['pairs']} paired tasks across eight strata    /    {len(first)} matched first full searches",
        size=11,
        color=GREY,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, lw=3, label=m)
            for c, m in [(PURPLE, "R252"), (GREEN, "R253")]
        ],
        loc="upper right",
        bbox_to_anchor=(0.963, 0.939),
        ncol=2,
        frameon=False,
    )
    ax = fig.add_axes((0.11, 0.25, 0.22, 0.46))
    fig.text(0.045, 0.755, "A    Success rate difference", weight="bold", size=12)
    ax.axvline(0, color=GREY, lw=1, ls="--")
    labels = ["R252", "D24", "D8", "S12"]
    for i, k in enumerate(labels):
        r = tests[k]
        lo, mid, hi = (float(r[key]) for key in ("lo", "pp", "hi"))
        color = INK if i == 0 else GREEN
        ax.plot([lo, hi], [i, i], color=color, lw=2)
        ax.plot(mid, i, "o", color=color, ms=7)
        ax.text(mid, i - 0.22, f"{mid:+.2f}", ha="center", size=9.5)
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.55, -0.58)
    ax.set_xlabel("R253 minus reference (pp)", labelpad=9)
    ax.grid(axis="x", alpha=0.16)
    for x, metric, title, xlabel, width, unit in (
        (0.41, "cpu", "B    Decision time", "CPU per decision (ms)", 450, 1000),
        (0.718, "span", "C    Spatial reach", "Distance to coarse cell (m)", 2.6, 1),
    ):
        ax = fig.add_axes((x, 0.25, 0.247, 0.46))
        fig.text(x - 0.032, 0.755, title, weight="bold", size=12)
        for arm, c in (("R252", PURPLE), ("R253", GREEN)):
            vals = np.sort([unit * float(r[arm + "_" + metric]) for r in first])
            ax.step(
                np.r_[-0.01, vals, max(vals.max(), width)],
                np.r_[0, np.arange(1, len(vals) + 1) * 100 / len(vals), 100],
                where="post",
                color=c,
                lw=2.2,
            )
        if metric == "cpu":
            ax.axvline(150, color=GREY, lw=1, ls="--")
            ax.text(161, 9, "150 ms", color=GREY)
        ax.set_xlim(-0.01 * width, width)
        ax.set_ylim(-1, 103)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="y", alpha=0.22)
        ax.set_xlabel(xlabel, labelpad=9)
    fig.text(
        0.045,
        0.083,
        "A   95% confidence intervals from 20,000 stratified seed-block resamples.    B–C   Cumulative share at or below each threshold.",
        size=10,
        color=GREY,
    )
    fig.text(
        0.045,
        0.041,
        "Spatial reach includes reused physical prefixes with at least 5% arrival mass. It measures displacement, not additional independent search depth.",
        size=10,
        color=GREY,
    )
    fig.savefig(output, metadata={"Date": None} if output.suffix == ".svg" else {}, dpi=115)
    plt.close(fig)
    if output.suffix == ".svg":
        output.write_text(
            "\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    plot(args.folder, args.output)

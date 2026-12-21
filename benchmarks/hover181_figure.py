"""Generate R181 cost and outcome panels from the verified tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability181"


def table(name):
    with (ROOT / f"{name}.csv").open() as fh:
        return list(csv.DictReader(fh))


def plot():
    stat = {(r["mode"], r["arm"]): r for r in table("summary")}
    arms = ["base", "wide", "auto"]
    labels = ["Original", "Up to 4x", "Before cap"]
    items = {r["arm"]: r for r in table("costs")}
    navy = "#173b56"
    teal = "#008879"
    orange = "#c75323"
    gray = "#a5b7c8"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#ccd6db",
            "text.color": navy,
            "xtick.color": "#365165",
            "ytick.color": "#365165",
        }
    )
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(14, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.3]}
    )
    fig.subplots_adjust(left=0.047, right=0.985, top=0.75, bottom=0.22, wspace=0.27)
    fig.text(
        0.035,
        0.91,
        "R181    |    Grid compression, search cost and control outcomes",
        size=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.84,
        "32 paired starts   /   4,000 model calls per decision   /   1.50 CPU seconds in the two deadline tests",
        size=11,
        color="#466478",
    )
    for ax, title in zip(
        (a, b, c),
        [
            "A   Coarsest grid per iteration",
            "B   Expansions per decision",
            "C   Successful runs out of 32",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", size=12, weight="bold", pad=10)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e0e6ea")
        ax.set_axisbelow(True)

    def vals(k):
        return np.array([float(items[g][k]) for g in arms])

    for ax, v, w, keys, digits in [
        (a, vals("fine") - vals("merged"), vals("extra"), ("Projected", "Additional"), 1),
        (b, vals("final"), vals("nodes") - vals("final"), ("Final chains", "Other work"), 0),
    ]:
        ax.bar(labels, v, 0.62, color=navy, label=keys[0])
        ax.bar(labels, w, 0.62, bottom=v, color=gray, label=keys[1])
        ax.set_ylim(0, 1.31 * max(v + w))
        ax.legend(
            ncol=2,
            frameon=False,
            loc="upper center",
            fontsize=9,
            handlelength=1,
            columnspacing=1.1,
        )
        for j, t in enumerate(v + w):
            ax.text(j, t + 0.025 * max(v + w), f"{t:,.{digits}f}", ha="center", weight="bold")
            ax.text(
                j,
                v[j] / 2,
                f"{v[j]:,.{digits}f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
    x = np.arange(5)
    for i, (mode, label, color) in enumerate(
        [("calls", "Calls only", teal), ("cpu", "Cold", gray), ("warm", "Preloaded", orange)]
    ):
        h = [int(stat[mode, g]["ok"]) for g in [*arms, "fine", "cem"]]
        bars = c.bar(x + (i - 1) * 0.25, h, 0.23, label=label, color=color)
        c.bar_label(bars, padding=2, fontsize=9)
    c.set_xticks(x, [*labels[:2], "Before\ncap", "Fine only", "CEM"])
    c.set_ylim(0, 42)
    c.set_yticks([0, 8, 16, 24, 32])
    c.legend(
        ncol=3, frameon=False, loc="upper center", fontsize=9, handlelength=1, columnspacing=1.1
    )
    fig.text(
        0.035,
        0.072,
        "A and B use the first decision only. “Before cap” uses the adaptive widths before the action-spacing constraint.",
        color="#466478",
    )
    fig.text(
        0.035,
        0.028,
        "The preloaded test initializes the runtime before forking. No test cases or planning results are precomputed.",
        color="#466478",
    )
    fig.savefig(ROOT / "hover.png", dpi=155)


if __name__ == "__main__":
    plot()

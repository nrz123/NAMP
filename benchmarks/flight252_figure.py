"""Generate the manuscript figure from paired outcomes and unrounded profile counts."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter

from benchmarks.flight250_effects import read

BLUE = "#125c9c"
GREEN = "#007668"
CHARCOAL = "#1a2e40"
ORANGE = "#b34e17"
GRAY = "#7b8697"


def plot(folder, output):
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#b9c3cf",
            "text.color": CHARCOAL,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "flight252",
        }
    )
    fig = plt.figure(figsize=(12.2, 6.2))
    fig.text(0.05, 0.926, "Closed-loop flight under wind disturbances", size=19, weight="bold")
    fig.text(
        0.05,
        0.872,
        "960 paired tasks in the main study and 384 new tasks at a shifted, narrower gate",
        size=11,
    )
    a = fig.add_axes((0.195, 0.214, 0.29, 0.51))
    b = fig.add_axes((0.605, 0.214, 0.35, 0.51))
    fig.text(0.05, 0.784, "A    Success rate difference", size=12, weight="bold")
    fig.text(0.582, 0.784, "B    Success within a CPU deadline", size=12, weight="bold")
    rows = [
        (0, "persistent", "Persistent I"),
        (0, "replication", "Persistent II"),
        (0, "independent", "Independent"),
        (0, "transfer", "3.6 m courses"),
        (0, "distant", "4.5 m courses"),
        (0, "calm", "No wind"),
        (0, "all", "Main study"),
        (1, "combined", "Shifted gate"),
    ]
    contrasts = {
        (i, r["scope"], r["reference"]): r
        for i, base in enumerate((folder, folder / "shift"))
        for r in read(base, "contrasts")
    }
    a.axvline(0, color="#415469", linewidth=1, zorder=1)
    a.axhspan(5.55, 7.5, color="#f1f5f8", zorder=0)
    for i, (tag, scope, _) in enumerate(rows):
        for ref, offset, color, marker in (
            ("R251", -0.135, BLUE, "o"),
            ("D24", 0.135, ORANGE, "D"),
        ):
            r = contrasts[tag, scope, ref]
            x, lo, hi = (float(r[k]) for k in ("pp", "lo", "hi"))
            a.errorbar(
                x,
                i + offset,
                xerr=[[x - lo], [hi - x]],
                fmt=marker,
                color=color,
                markersize=5,
                capsize=2.5,
                lw=1.55,
            )
    a.set_yticks(range(len(rows)), [v[2] for v in rows])
    a.tick_params(axis="y", length=0, pad=8)
    a.set_ylim(7.5, -0.5)
    a.set_xlim(-6, 22)
    a.set_xticks([-5, 0, 5, 10, 15, 20])
    a.set_xlabel("R252 minus reference (percentage points)", labelpad=9)
    a.grid(axis="x", color="#e2e8ed", linewidth=0.7)
    a.legend(
        [
            Line2D([], [], color=c, marker=m, lw=1.5, markersize=5)
            for c, m in ((BLUE, "o"), (ORANGE, "D"))
        ],
        ["vs R251", "vs CEM24"],
        loc="upper center",
        bbox_to_anchor=(0.50, 1.121),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    data = read(folder, "episodes")
    for arm, color, style, label in (
        ("R251", GRAY, "--", "R251"),
        ("D8", GREEN, ":", "CEM8"),
        ("D24", ORANGE, "-.", "CEM24"),
        ("R252", BLUE, "-", "R252"),
    ):
        part = [r for r in data if r["arm"] == arm]
        values = sorted(1000 * float(r["max_cpu"]) for r in part if r["outcome"] == "success")
        x = np.array([0, *values, 3500])
        y = np.r_[np.arange(len(values) + 1), len(values)] * 100 / len(part)
        b.step(x, y, where="post", color=color, lw=2, ls=style, label=label)
    b.axvline(150, color="#5c6773", linewidth=1, ls="--")
    b.text(157, 7, "150 ms", color="#5c6773", size=9)
    b.set(xscale="log", xlim=(25, 3000), ylim=(0, 100), ylabel="Successful tasks (%)")
    b.xaxis.set_major_locator(FixedLocator([25, 50, 100, 250, 500, 1000, 3000]))
    b.xaxis.set_major_formatter(ScalarFormatter())
    b.set_xlabel("CPU limit per decision (ms, log scale)", labelpad=9)
    b.grid(axis="y", color="#e2e8ed", linewidth=0.7)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.121),
        ncol=4,
        frameon=False,
        fontsize=9,
        handlelength=1.65,
        columnspacing=1.1,
        handletextpad=0.45,
    )
    fig.text(
        0.05,
        0.066,
        "A   Bars show 95% paired seed-block bootstrap intervals. The two CEM references use online wind forecasts.",
        size=9,
    )
    fig.text(
        0.05,
        0.028,
        "B   Main study only. A task counts as successful only if it reaches the goal and every recorded decision meets the deadline.",
        size=9,
    )
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    if output.suffix == ".svg":
        source = output.read_text(encoding="utf-8")
        output.write_text(
            "".join(line.rstrip() + "\n" for line in source.splitlines()), encoding="utf-8"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    plot(args.folder, args.output)

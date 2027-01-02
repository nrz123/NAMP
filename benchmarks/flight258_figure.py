"""Closed loop effects, within-start probes and per-decision limits."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from benchmarks.flight250_effects import read

INK = "#142e44"
PURPLE = "#705790"
GREEN = "#00766c"
GREY = "#536777"
RED = "#b24c2f"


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
            "svg.hashsalt": "flight258",
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(14.5, 6.1))
    tests = {
        r["reference"]: r
        for r in read(folder, "contrasts")
        if r["scope"] == "all" and r["comparison"] == "R258"
    }
    first = read(folder, "first")
    cap = {
        r["arm"]: int(r["success"])
        for r in read(folder / "caps", "summary")
        if r["budget"] == "cpu"
    }
    reverse = {r["arm"]: int(r["success"]) for r in read(folder / "caps", "reverse_summary")}
    fig.text(
        0.045,
        0.905,
        "Testing coarse transitions and protecting viable routes",
        size=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.845,
        "R258   /   480 new physical starts   /   960 tasks across eight strata",
        size=11,
        color=GREY,
    )
    a = fig.add_axes((0.106, 0.276, 0.218, 0.405))
    fig.text(0.045, 0.756, "A    Success rate difference", weight="bold", size=12)
    a.axvline(0, color=GREY, lw=1, ls="--")
    labels = ["R256", "R257", "Pace", "Trust", "D24", "S12"]
    for i, k in enumerate(labels):
        r = tests[k]
        lo, mid, hi = (float(r[key]) for key in ("lo", "pp", "hi"))
        color = INK if i == 0 else PURPLE if i < 4 else GREEN
        a.plot([lo, hi], [i, i], color=color, lw=2.2)
        a.plot(mid, i, "o", color=color, ms=6.7)
        a.text(mid, i - 0.26, f"{mid:+.2f}" if mid else "0.00", ha="center", size=9.5)
    a.set_yticks(range(6), labels)
    a.set_ylim(5.5, -0.65)
    a.grid(axis="x", alpha=0.16)
    a.set_xlabel("R258 minus reference (pp)", labelpad=9)
    b = fig.add_axes((0.418, 0.276, 0.212, 0.405))
    fig.text(0.37, 0.756, "B    Effective coarse depth", weight="bold", size=12)
    names = ["R256", "R257", "Pace", "Trust", "R258"]
    depth = [sum(int(r[k + "_depth"]) for r in first) / len(first) for k in names]
    bars = b.barh(names, depth, color=[INK, INK, INK, PURPLE, GREEN], height=0.53)
    b.bar_label(bars, padding=4, fmt="%.2f", fontsize=9.5)
    b.set_xlim(0, 4.35)
    b.set_xticks(range(5))
    b.invert_yaxis()
    b.set_xlabel(f"Mean layers, {len(first)} matched decisions", labelpad=9)
    c = fig.add_axes((0.742, 0.276, 0.211, 0.405))
    fig.text(0.69, 0.756, "C    150 ms CPU limit", weight="bold", size=12)
    order = ["R256", "R257", "Pace", "Trust", "R258", "D24", "S12"]
    for i, label in enumerate(order):
        x, y = cap[label], reverse[label]
        c.plot([x, y], [i, i], color=GREY, linewidth=1, zorder=1)
        c.scatter(x, i, s=55, edgecolors=INK, facecolors="white", linewidth=1.6, zorder=2)
        c.scatter(y, i, s=22, color=GREEN, zorder=3)
        c.text(max(x, y) + 1.4, i, f"{x} / {y}", va="center", size=9.4)
    c.set_yticks(range(len(order)), order)
    lower = 5 * (min(*cap.values(), *reverse.values()) // 5) - 5
    c.set_xlim(lower, 76)
    c.set_xticks(range(lower, 66, 10))
    c.set_ylim(6.6, -0.6)
    c.grid(axis="x", alpha=0.16)
    c.set_xlabel("Successful flights out of 64", labelpad=9)
    fig.text(
        0.045,
        0.112,
        "A   95% intervals from 20,000 stratified seed-block resamples.     B   Deepest coarse layer carrying at least 5% mass at first full search.",
        size=10,
        color=GREY,
    )
    fig.text(
        0.045,
        0.067,
        "C   Same 64 tasks on two pinned-core runs. Open circles show the original order, green dots the reversed order. Timeouts count as failures.",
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

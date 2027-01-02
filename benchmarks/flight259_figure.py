"""Replot paired outcomes, measured resource trade-offs and diagnostic reliability."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from benchmarks.flight250_effects import read

INK = "#19354C"
GREEN = "#007569"
GOLD = "#A76B1E"
PURPLE = "#705790"
GREY = "#536777"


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
            "svg.hashsalt": "flight259",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(15, 6.2))
    fig.text(
        0.04, 0.907, "Do better route forecasts lead to safer flights?", size=20, weight="bold"
    )
    fig.text(
        0.04,
        0.844,
        "R259   /   480 new physical starts   /   960 paired tasks   /   240 independent seed blocks",
        size=11,
        color=GREY,
    )
    reference = ["R256", "Pace", "R258", "Route", "D24", "S12"]
    tests = {
        r["reference"]: r
        for r in read(folder, "contrasts")
        if r["scope"] == "all" and r["comparison"] == "R259"
    }
    safety = {
        r["reference"]: r
        for r in read(folder, "collision")
        if r["event"] == "post" and r["comparison"] == "R259"
    }
    a = fig.add_axes((0.091, 0.275, 0.223, 0.412))
    fig.text(0.04, 0.755, "A    Paired improvement", weight="bold", size=12)
    a.axvline(0, color=GREY, lw=1, ls="--")
    for i, k in enumerate(reference):
        for off, group, color, label in (
            (-0.135, tests, INK, "Success gained"),
            (0.135, safety, GREEN, "Collision avoided"),
        ):
            row = group[k]
            lo, mid, hi = (float(row[t]) for t in ("lo", "pp", "hi"))
            a.plot([lo, hi], [i + off] * 2, color=color, lw=2.1)
            a.plot(mid, i + off, "o", color=color, ms=5.8, label=label if not i else None)
    a.set_yticks(range(6), reference)
    a.set_ylim(5.5, -0.65)
    a.grid(axis="x", alpha=0.15)
    a.set_xlabel("Favors R259 to the right (pp)", labelpad=7)
    a.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.405),
        ncol=2,
        fontsize=9,
        handletextpad=0.1,
        columnspacing=0.5,
    )
    b = fig.add_axes((0.391, 0.275, 0.222, 0.412))
    fig.text(0.35, 0.755, "B    Planning cost per flight", weight="bold", size=12)
    table = {r["arm"]: r for r in read(folder, "summary") if r["scope"] == "all"}
    colors = [INK, INK, PURPLE, PURPLE, GREEN, GOLD, GOLD]
    arms = ["R256", "Pace", "R258", "Route", "R259", "D24", "S12"]
    for i, (k, color) in enumerate(zip(arms, colors, strict=True)):
        row = table[k]
        ms = float(row["cpu"]) * 1000 / int(row["n"])
        cost = int(row["calls"]) / int(row["n"])
        b.barh(i, ms, height=0.58, color=color)
        b.text(ms + 8, i, f"{ms:.0f} / {cost:,.0f}", va="center", size=9.7)
    b.set_yticks(range(len(arms)), arms)
    b.set_ylim(6.6, -0.6)
    b.set_xlim(0, 1.52 * max(float(r["cpu"]) * 1000 / int(r["n"]) for r in table.values()))
    b.set_xlabel("CPU time (ms)", labelpad=7)
    fig.text(0.391, 0.128, "Labels show milliseconds / dynamics calls", color=GREY, size=9)
    c = fig.add_axes((0.714, 0.275, 0.232, 0.412))
    fig.text(0.683, 0.755, "C    Held-out route forecasts", weight="bold", size=12)
    block = {
        (r["group"], r["event"]): r for r in read(folder, "reliability") if r["subset"] == "all"
    }
    labels = ["Goal", "Post", "Pass", "Goal", "Post", "Pass"]
    for i, key in enumerate(block):
        r = block[key]
        x, y = (100 * float(r[z]) for z in ("predicted", "observed"))
        c.plot([x, y], [i, i], color=GREY, lw=1.6)
        c.plot(
            x, i, "o", mec=INK, mfc="white", mew=1.5, ms=8, label="Predicted" if not i else None
        )
        c.plot(y, i, "o", color=GREEN, ms=5, label="Observed" if not i else None)
    c.set_yticks(range(6), labels)
    c.set_xlim(-2, 102)
    c.set_ylim(5.55, -0.6)
    c.axhline(2.5, lw=0.8, color="#bac9d0")
    c.grid(axis="x", alpha=0.16)
    c.set_xlabel("Probability (%)", labelpad=7)
    c.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.405),
        frameon=False,
        ncol=2,
        fontsize=9,
        handletextpad=0.25,
    )
    for y, label in ((0.565, "Root"), (0.368, "Suffix")):
        fig.text(0.657, y, label, rotation=90, color=GREY, ha="center", va="center", size=9)
    fig.text(
        0.04,
        0.045,
        "A   95% intervals from 20,000 stratified seed-block resamples.      B   All outcomes included.      C   Fixed feedback with eight fresh wind draws per candidate.",
        size=9.4,
        color=GREY,
    )
    fig.savefig(output, dpi=130, metadata={"Date": None} if output.suffix == ".svg" else {})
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

"""Reproduce the two paired contrasts and the common-state action funnel."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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
            "svg.hashsalt": "flight254",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(13.6, 6.1))
    tests = {r["reference"]: r for r in read(folder, "contrasts") if r["scope"] == "all"}
    rows = read(folder, "first")
    fig.text(0.05, 0.91, "Early coarse guidance in closed-loop flight", size=19, weight="bold")
    fig.text(
        0.05,
        0.85,
        f"{tests['R253']['pairs']} paired tasks across eight strata   /   {len(rows)} matched first full searches",
        size=11,
        color=GREY,
    )
    a = fig.add_axes((0.11, 0.26, 0.23, 0.44))
    fig.text(0.05, 0.76, "A    Success rate difference", weight="bold", size=12)
    a.axvline(0, color=GREY, lw=1, ls="--")
    labels = ["R253", "Geom", "D24", "S12"]
    for i, k in enumerate(labels):
        r = tests[k]
        lo, mid, hi = (float(r[key]) for key in ("lo", "pp", "hi"))
        color = INK if i == 0 else PURPLE if i == 1 else GREEN
        a.plot([lo, hi], [i, i], color=color, lw=2.2)
        a.plot(mid, i, "o", color=color, ms=7)
        a.text(mid, i - 0.22, f"{mid:+.2f}", ha="center", size=9.5)
    a.set_yticks(range(4), labels)
    a.set_ylim(3.55, -0.58)
    a.grid(axis="x", alpha=0.16)
    a.set_xlabel("R254 minus reference (pp)", labelpad=9)
    b = fig.add_axes((0.413, 0.26, 0.238, 0.44))
    fig.text(0.393, 0.76, "B    First full decision", weight="bold", size=12)
    for i, (label, n) in enumerate(
        (
            ("Tested a new route", sum(int(x["tested"]) for x in rows)),
            ("Two backed values", sum(int(x["two"]) for x in rows)),
            ("Proposal sign changed", sum(int(x["changed_sign"]) for x in rows)),
            ("First control changed", sum(int(x["Geom_changed"]) for x in rows)),
            (
                "Outcome changed",
                sum(int(x["Geom_changed"]) and bool(int(x["Geom_gain"])) for x in rows),
            ),
        )
    ):
        b.text(0, i - 0.16, label, va="center", size=10)
        b.text(len(rows), i - 0.16, str(n), ha="right", va="center", weight="bold")
        b.barh(i + 0.18, len(rows), height=0.22, color="#e1e9ed")
        b.barh(i + 0.18, n, height=0.22, color=PURPLE if i > 1 else GREEN)
    b.set(xlim=(0, len(rows)), ylim=(4.5, -0.5))
    b.axis("off")
    c = fig.add_axes((0.724, 0.26, 0.236, 0.44))
    fig.text(0.696, 0.76, "C    CPU per first decision", weight="bold", size=12)
    for m, color in (("R253", INK), ("Geom", PURPLE), ("R254", GREEN)):
        v = np.sort([1000 * float(r[m + "_cpu"]) for r in rows])
        c.step(
            np.r_[-1, v, max(v.max(), 450)],
            np.r_[0, np.arange(1, len(v) + 1) * 100 / len(v), 100],
            where="post",
            color=color,
            lw=2,
            label=m,
        )
    c.axvline(150, color=GREY, lw=1, ls="--")
    c.set(xlim=(-2, 450), ylim=(-1, 103))
    c.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    c.grid(axis="y", alpha=0.22)
    c.legend(loc="lower right", frameon=False)
    c.set_xlabel("Cumulative share by time (ms)", labelpad=9)
    fig.text(
        0.05,
        0.105,
        "A   95% intervals from 20,000 stratified seed-block resamples.    B   Matched R254 vs Geom, counting immediate action switches only.",
        size=10,
        color=GREY,
    )
    fig.text(
        0.05,
        0.061,
        "Geom retains the complete multiscale planner and adaptive budgets. Only the direction of the extra proposal uses geometry alone.",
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

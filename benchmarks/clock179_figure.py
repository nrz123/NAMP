"""Replot verified common-state and closed-loop results."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "portability179"


def index(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8") as f:
        return {r["arm"]: r for r in csv.DictReader(f)}


def main(folder=ROOT):
    same = index(folder, "same")
    full = index(folder, "summary")
    tests = index(folder, "primary")
    controls = index(folder, "controls")
    ink, muted, rule = "#173656", "#506883", "#dce6ee"
    teal, gold, blue = "#06786e", "#b65b1d", "#3169a4"
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": ink,
            "axes.titlecolor": ink,
            "axes.labelcolor": muted,
            "xtick.color": ink,
            "ytick.color": muted,
            **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.5))
    fig.subplots_adjust(
        left=0.151, right=0.96, top=0.81, bottom=0.147, wspace=0.50, hspace=0.46
    )
    fig.text(
        0.038,
        0.927,
        "NAMP   /   R179     Time resolution and inventory control",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.038,
        0.879,
        f"Decision 8  ·  {same['A']['n']} shared histories per arm        /        Closed loop  ·  {full['A']['n']} trials per arm        /        24 steps per task",
        color=muted,
        fontsize=11.4,
    )
    names = [
        "A    Original",
        "B    Fixed time grid",
        "C    Up to 0.5 step",
        "D    Up to 1 step",
        "E    Transfer filter",
    ]
    colors = [blue, teal, teal, teal, gold]
    for ax in axes.flat:
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color=rule, lw=0.8)
        ax.set_axisbelow(True)
    for ax, key, title, scale in [
        (axes[0, 0], "l3_mismatch_time_only", "Time-only mismatch at L3", 100),
        (axes[0, 1], "l3_aligned", "Verified L3 horizon in steps", 1),
    ]:
        x = [float(same[a][key]) * scale for a in "ABCDE"]
        ax.set_title(title, loc="left", pad=12, weight="bold")
        ax.barh(range(5), x, height=0.50, color=colors)
        ax.set_yticks(range(5), names)
        ax.set_ylim(4.6, -0.6)
        ax.set_xlim(0, max(x) * 1.26)
        if scale == 100:
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        for i, v in enumerate(x):
            ax.text(
                v + 0.025 * max(x), i, f"{v:.1f}%" if scale == 100 else f"{v:.2f}", va="center"
            )
    ax = axes[1, 0]
    ax.set_title("Success over 24 steps", loc="left", pad=12, weight="bold")
    values = [float(full[a]["success"]) for a in "ABCDE"] + [
        int(controls[a]["ok"]) / int(controls[a]["n"]) for a in ("500", "4000")
    ]
    ax.barh(range(7), values, height=0.55, color=colors + [muted, muted])
    ax.set_yticks(range(7), names + ["Replan 500", "Replan 4,000"])
    ax.set_ylim(6.6, -0.6)
    ax.set_xlim(0, 1.26)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for i, v in enumerate(values):
        ax.text(v + 0.022, i, f"{100 * v:.1f}%", va="center")
    ax = axes[1, 1]
    ax.set_title("Success change vs A in percentage points", loc="left", pad=12, weight="bold")
    ax.axvline(0, color=ink, lw=1.1)
    for i, a in enumerate("BCDE"):
        d, lo, hi = [100 * float(tests[a][k]) for k in ["delta", "low", "high"]]
        ax.plot([lo, hi], [i, i], lw=2.2, color=colors[i + 1])
        ax.scatter(d, i, s=56, color=colors[i + 1], zorder=3)
        ax.text(d, i - 0.25, f"{d:+.1f}", va="center", ha="center")
    ax.set_yticks(range(4), names[1:])
    ax.set_ylim(3.55, -0.7)
    ax.margins(x=0.12)
    fig.text(
        0.037,
        0.058,
        "Intervals resample whole seeds and keep both training streams together. Replan uses nominal dynamics and a per-decision call cap.",
        color=muted,
        fontsize=10,
    )
    fig.text(
        0.037,
        0.030,
        "The top panels use identical baseline histories. The lower panels use independently controlled trajectories.",
        color=muted,
        fontsize=10,
    )
    fig.savefig(folder / "audit.png", dpi=166)
    plt.close(fig)


if __name__ == "__main__":
    main()

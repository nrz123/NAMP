"""用 R163 的逐步汇总画图，保留各步仍在场的轨迹数。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "portability163"


def draw():
    with (ROOT / "by_step.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = [int(r["step"]) for r in rows]
    ink, teal, orange = "#1a354c", "#02756e", "#b6491c"
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.15, hspace=0.46)
    for ax in (a, b):
        ax.set_xlim(0.4, 16.6)
        ax.axvspan(5.5, 10.5, color="#e7f2ef", zorder=-2)
        ax.axvline(10.5, color=ink, ls="--", lw=1)
        ax.grid(axis="y", color="#d9e2e8", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
    a.set_title(
        "A   Estimated value minus exact value", color=ink, loc="left", pad=10, weight="bold"
    )
    a.axhline(0, color=ink, lw=0.9)
    for field, label, color, marker in [
        ("error", "Optimal command", teal, "o"),
        ("exec_error", "Executed command", orange, "^"),
    ]:
        a.plot(
            x, [float(r[field]) for r in rows], marker=marker, color=color, lw=2, label=label
        )
    a.legend(loc="lower right", frameon=False)
    a.set_ylim(-0.45, 0.75)
    a.text(8, 0.63, "Preparation", ha="center", color=teal, weight="bold")
    a.text(10.67, 0.66, "Demand peak starts", color=ink)
    b.set_title(
        "B   Mean loss from the executed command", color=ink, loc="left", weight="bold", pad=10
    )
    y = [float(r["regret"]) for r in rows]
    b.bar(x, y, color=[orange if i == 8 else ink for i in x], width=0.66)
    b.set_ylim(0, 0.39)
    b.text(8, y[7] + 0.012, f"{y[7]:.3f}", ha="center", color=orange, weight="bold")
    b.set_xticks(x, [f"{i}\n{row['n']}" for i, row in zip(x, rows, strict=True)])
    b.text(-0.06, -0.035, "Step\nn", transform=b.transAxes, ha="center", va="top", color=ink)
    fig.text(
        0.10,
        0.945,
        "R163    Inventory decisions across 32 paired seeds",
        weight="bold",
        size=14,
        color=ink,
    )
    fig.text(
        0.10,
        0.035,
        "Each step includes only trajectories still active. The last two steps have 10 and 1 observation(s).",
        color=ink,
        size=10,
    )
    fig.savefig(ROOT / "timing.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()

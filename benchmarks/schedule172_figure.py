"""从核验后的配对区间与估值差绘制 R172 结果。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability172"


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def draw():
    ink, muted, teal, rust, line = "#17344e", "#455e72", "#08796c", "#b84723", "#e0e8ef"
    margins = read("margins")
    paired = [r for r in read("paired") if r["contrast"] == "D-B"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 5.1))
    fig.subplots_adjust(left=0.177, right=0.96, top=0.75, bottom=0.233, wspace=0.34)
    fig.text(
        0.035,
        0.90,
        "R172    |    What changes when the leading action is reviewed?",
        color=ink,
        weight="bold",
        fontsize=16,
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.set_axisbelow(True)
    a.set_title(
        "Dynamic minus fixed review", loc="left", pad=13, fontsize=12, color=ink, weight="bold"
    )
    a.axvline(0, color=muted, ls="--", lw=1)
    a.grid(axis="x", color=line)
    labels = ["Unreviewed choice", "Optimum covered", "Optimal choice", "Task completion"]
    a.set_yticks([3, 2, 1, 0], labels)
    a.set_ylim(-0.52, 3.7)
    lows = []
    highs = []
    for y, k in zip([3, 2, 1, 0], ["outside", "coverage", "hit", "success"], strict=True):
        r = next(r for r in paired if r["metric"] == k)
        lo, d, hi = [100 * float(r[z]) for z in ("lo", "d", "hi")]
        lows.append(lo)
        highs.append(hi)
        color = teal if (d >= 0) != (k == "outside") else rust
        a.plot([lo, hi], [y, y], lw=3, color=color, solid_capstyle="round")
        a.scatter(d, y, s=80, color=color, edgecolor="white", zorder=4)
        a.text(d, y + 0.2, f"{d:+.1f}", ha="center", color=color, weight="bold")
    a.set_xlim(min(lows) - 3, max(highs) + 3)
    a.set_xlabel("Percentage points  •  paired 95% intervals", color=muted, labelpad=10)
    b.set_title(
        "Unreviewed winner minus reviewed choice",
        loc="left",
        pad=13,
        color=ink,
        weight="bold",
        fontsize=12,
    )
    x = np.array([float(r["exact_gap"]) for r in margins])
    y = np.array([float(r["adjusted_gap"]) for r in margins])
    limits = [min(min(x), min(y)) - 0.08, max(max(x), max(y)) + 0.08]
    b.grid(color=line)
    b.axhline(0, lw=0.8, color=muted)
    b.axvline(0, lw=0.8, color=muted)
    b.plot(limits, limits, ls="--", color=muted, lw=1)
    b.scatter(
        x,
        y,
        s=25,
        alpha=0.6,
        c=np.where(x < -1e-10, rust, teal),
        edgecolor="white",
        linewidth=0.35,
    )
    b.set(xlim=limits, ylim=limits)
    b.set_xlabel("Exact return gap", color=muted, labelpad=10)
    b.set_ylabel("Estimated gap", color=muted)
    fig.text(
        0.035,
        0.055,
        f"Left: matched decisions and closed-loop trials.    Right: {len(x)} disagreements with at least one completed review. Dashed line marks equal gaps.",
        color=muted,
        fontsize=10,
    )
    fig.savefig(ROOT / "audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()

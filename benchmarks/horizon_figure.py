"""用新种子上同首档的成对数据绘制 R166 时域图。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability166"


def draw():
    with (ROOT / "horizons.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "new"]
    ink, teal, orange = "#1a354c", "#02756e", "#b6491c"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.75, bottom=0.22, wspace=0.31)
    for ax in a, b:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.set_axisbelow(True)
    x = np.arange(4)
    a.set_title(
        "A   Chain layers and verified steps", color=ink, weight="bold", loc="left", pad=15
    )
    a.grid(axis="y", color="#d9e2e8")
    for key, label, color, marker in [
        ("raw", "Expanded layers", ink, "s"),
        ("direct", "Verified steps", teal, "o"),
        ("aligned", "Source-aligned steps", orange, "^"),
    ]:
        y = [float(r[key]) for r in rows]
        a.plot(x, y, marker=marker, lw=2.2, ms=7, color=color)
        a.text(3.13, y[-1], f"{y[-1]:.2f}", color=color, va="center", weight="bold")
        a.text(
            -0.13,
            {"raw": 9.5, "direct": 8.53, "aligned": 7.56}[key],
            label,
            color=color,
            fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
    a.set(
        xlim=(-0.2, 3.8),
        ylim=(0, 10),
        xticks=x,
        xticklabels=[f"L{i}\nn = {r['same']}" for i, r in enumerate(rows)],
    )
    b.set_title(
        "B   Verified gain over paired L0", color=ink, weight="bold", loc="left", pad=15
    )
    b.axvline(0, color=ink, lw=1)
    b.grid(axis="x", color="#d9e2e8")
    for j, r in enumerate(rows[1:]):
        y = 2 - j
        lo, d, hi = [float(r[k]) for k in ("low", "delta", "high")]
        b.plot([lo, hi], [y, y], lw=3, color=teal)
        b.scatter(d, y, color=teal, s=80, zorder=3)
        b.text(
            d, y + 0.17, f"+{d:.2f}  [{lo:.2f}, {hi:.2f}]", ha="center", color=teal, fontsize=10
        )
    b.set(
        xlim=(-0.05, 0.82),
        ylim=(-0.36, 2.55),
        yticks=[0, 1, 2],
        yticklabels=["L3", "L2", "L1"],
        xlabel="Physical steps",
    )
    fig.text(
        0.064, 0.9, "R166    Inventory planning at step 8", color=ink, weight="bold", size=16
    )
    fig.text(
        0.064,
        0.05,
        "32 paired seeds   /   63 decisions   /   Same first command within each scale pair   /   95% seed bootstrap intervals",
        color=ink,
        fontsize=10,
    )
    fig.savefig(ROOT / "horizon.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()

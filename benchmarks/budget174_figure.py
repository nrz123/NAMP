"""Offline depth and independently executed episode outcomes."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1] / "portability174"


def read(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    off = {r["arm"]: r for r in read("offline_summary")}
    ok = {r["arm"]: r for r in read("episodes_summary")}
    effects = {r["contrast"]: r for r in read("paired") if r["metric"] == "success"}
    ink = "#18324e"
    teal = "#08776b"
    light = "#a8d7ce"
    plt.rcParams.update(
        {
            "text.color": ink,
            "font.size": 11,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=0.146, bottom=0.24, top=0.75, right=0.875, wspace=0.31)
    fig.text(
        0.035,
        0.90,
        "NAMP   /   R174     Review depth and performance under a 4,000-call cap",
        fontsize=17,
        weight="bold",
    )
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7)
        axis.set_ylim(-0.5, 4.5)
        axis.grid(axis="x", color="#dfe6ea")
    ax.set_title(
        "Paired reviews on baseline decisions", loc="left", pad=18, weight="bold", fontsize=12
    )
    ax.set_yticks(
        range(4, -1, -1),
        [
            "A   Original",
            "B   Sequential",
            "C   Equal split",
            "D   Synchronous",
            "E   Cost forecast",
        ],
    )
    ax.set_xlim(0, 116)
    ax.set_xticks(range(0, 101, 25), [f"{i}%" for i in range(0, 101, 25)])
    ax.legend(
        handles=[
            Patch(color=teal, label="Full targets or terminal"),
            Patch(color=light, label="Short pair"),
        ],
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.09),
        fontsize=10,
    )
    bx.set_title(
        "Success difference vs B (points)", loc="left", pad=18, weight="bold", fontsize=12
    )
    bx.set_yticks([])
    bx.axvline(0, color="#8698af", ls="--", lw=1.3)
    bx.text(1.04, 1.08, "Won    Calls/step", transform=bx.transAxes, fontsize=10, weight="bold")
    for y, a in enumerate("EDCBA"):
        total, full = [100 * float(off[a][k]) for k in ("pair", "full")]
        ax.barh(y, full, height=0.52, color=teal)
        ax.barh(y, total - full, left=full, height=0.52, color=light)
        ax.text(
            total + 2,
            y,
            f"{total:.1f}%" if a != "A" else "No extra review",
            va="center",
            fontsize=10,
        )
        if a != "B":
            r = effects["B-A" if a == "A" else a + "-B"]
            x, lo, hi = [float(r[k]) * 100 for k in ("d", "lo", "hi")]
            if a == "A":
                x, lo, hi = -x, -hi, -lo
            bx.errorbar(
                [x], [y], xerr=[[x - lo], [hi - x]], fmt="o", ms=7, capsize=5, lw=2.2, color=ink
            )
            bx.text(x, y + 0.17, f"{x:+.2f}", ha="center", fontsize=10, weight="bold")
        else:
            bx.text(
                0,
                y,
                "Reference",
                va="center",
                ha="center",
                bbox=dict(facecolor="white", edgecolor="none"),
            )
        for dx, v in (
            (1.04, f"{round(float(ok[a]['success']) * int(ok[a]['n']))}/64"),
            (1.23, f"{float(ok[a]['per_step']):,.0f}"),
        ):
            bx.text(dx, y, v, transform=bx.get_yaxis_transform(), va="center", fontsize=10)
    bx.set_xlabel("Percentage points   /   95% paired intervals", labelpad=9, fontsize=10)
    fig.text(
        0.04,
        0.04,
        "Left   Steps 7–10 on A histories.     Right   24-step simulations on 32 new seeds and two frozen streams. Intervals resample seeds.",
        fontsize=10,
        color="#425872",
    )
    fig.savefig(ROOT / "audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

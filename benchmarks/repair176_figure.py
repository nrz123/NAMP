"""Negative first-action corrections and paired task outcomes."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "portability176"


def read(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    offline = {r["arm"]: r for r in read("offline_summary")}
    total = int(offline["B"]["n"])
    ok = {r["arm"]: r for r in read("episodes_summary")}
    effects = {r["contrast"]: r for r in read("paired") if r["metric"] == "success"}
    ink = "#18324e"
    teal = "#08776b"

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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    fig.subplots_adjust(left=0.146, bottom=0.24, top=0.75, right=0.856, wspace=0.28)
    fig.text(
        0.035,
        0.90,
        "NAMP   /   R176     Later-action repair under a fixed planning budget",
        fontsize=17,
        weight="bold",
    )
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7)
        axis.set_ylim(-0.5, 4.5)
        axis.grid(axis="x", color="#dfe6ea")
    ax.set_title(
        f"Optimal choices in {total} matched decisions",
        loc="left",
        pad=18,
        weight="bold",
        fontsize=12,
    )
    ax.set_yticks(
        range(5),
        [
            "E   Two alternatives",
            "D   Roll back",
            "C   First negative",
            "B   Sequential",
            "A   Original",
        ],
    )
    ax.set_xlim(0, 60)
    ax.set_xticks(range(0, 51, 10), [f"{i}%" for i in range(0, 51, 10)])
    ax.set_xlabel("Exact expected-return optimum   /   Steps 7–10", labelpad=9, fontsize=10)
    bx.set_title(
        "Success difference vs B (points)", loc="left", pad=18, weight="bold", fontsize=12
    )
    bx.set_yticks([])
    bx.axvline(0, color="#8698af", ls="--", lw=1.3)
    bx.text(1.04, 1.08, "Won    Calls/step", transform=bx.transAxes, fontsize=10, weight="bold")
    for y, a in enumerate("EDCBA"):
        v = float(offline[a]["hit"])
        ax.barh(y, v * 100, height=0.46, color=teal if a in "CDE" else "#607892")
        ax.text(v * 100 + 1, y, f"{round(v * total)}  ({v:.1%})", va="center", fontsize=10)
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
            (1.04, f"{round(float(ok[a]['success']) * int(ok[a]['n']))}/{ok[a]['n']}"),
            (1.24, f"{float(ok[a]['per_step']):,.0f}"),
        ):
            bx.text(dx, y, v, transform=bx.get_yaxis_transform(), va="center", fontsize=10)
    bx.set_xlabel("Percentage points   /   95% paired intervals", labelpad=9, fontsize=10)
    fig.text(
        0.04,
        0.04,
        "Left   Same histories from A.      Right   24-step simulations with two frozen learners. Paired intervals resample all 32 seeds.",
        fontsize=10,
        color="#425872",
    )
    fig.savefig(ROOT / "audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

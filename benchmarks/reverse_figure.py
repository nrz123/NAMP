"""从已核验 CSV 重绘 R169 的估值和失败时间分布。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability169"


def rows(key):
    with (ROOT / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def draw():
    ink, green, red, line = "#173752", "#00746c", "#bd4f23", "#e9eff3"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.7))
    fig.subplots_adjust(left=0.095, right=0.97, top=0.75, bottom=0.22, wspace=0.27)
    fig.text(
        0.035,
        0.91,
        "R169    |    Arrival states under inventory shocks",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
        ax.set_axisbelow(True)
    d = [
        r
        for r in rows("summary")
        if r["group"] == "new" and r["arm"] == "C" and r["category"] != "all"
    ]
    y = np.arange(3)
    a.set_title("Value of the reverse choice", loc="left", color=ink, weight="bold", pad=12)
    a.axvline(0, color=ink, lw=0.9)
    for dx, k, c, label in [
        (-0.17, "q", green, "NAMP"),
        (0.17, "nominal", red, "Nominal optimal continuation"),
    ]:
        bars = a.barh(y + dx, [float(r[k]) for r in d], height=0.29, color=c, label=label)
        a.bar_label(bars, fmt="%.3f", padding=3, fontsize=9, color=ink)
    a.set_yticks(
        y,
        [
            f"{s}\n(n={r['count']})"
            for s, r in zip(("No option", "Unsafe", "Safe"), d, strict=True)
        ],
    )
    a.set_xlim(-1, 0.47)
    a.invert_yaxis()
    a.grid(axis="x", color=line)
    b.set_title(
        "When a safe finish became impossible", loc="left", color=ink, weight="bold", pad=12
    )
    b.axvspan(6.5, 10.5, color="#edf6f5")
    for k, c, label in [
        ("tape", green, "First loss on observed shocks"),
        ("steps", red, "Boundary exit"),
    ]:
        xy = {
            int(r["step"]): int(r["count"])
            for r in rows("timing")
            if r["arm"] == "C" and r["event"] == k
        }
        assert sum(xy.values()) == 57
        x = np.arange(1, 25)
        b.plot(x, [xy.get(t, 0) for t in x], marker="o", ms=4, color=c, lw=2, label=label)
    b.set_xticks([1, 4, 7, 10, 13, 16, 19, 22, 24])
    b.set_yticks(range(0, 21, 4))
    b.set_ylabel("Failed episodes", color=ink)
    b.grid(axis="y", color=line)
    for ax in (a, b):
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.04, -0.34),
            frameon=False,
            ncol=2,
            labelcolor=ink,
            fontsize=9,
        )
    fig.savefig(ROOT / "audit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()

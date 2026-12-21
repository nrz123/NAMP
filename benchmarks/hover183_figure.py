"""Replot verified tables. Matplotlib and Noto Sans CJK JP are optional."""

import csv
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from experiments.hover183 import ROOT

INK = "#142e43"
SLATE = "#51687a"
TEAL = "#00796f"
ORANGE = "#c06025"
GREY = "#b0bdc9"
LIGHT = "#e1e9ed"


def table(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure():
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "text.color": INK,
            "axes.unicode_minus": False,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "font.size": 11,
        }
    )
    data = {(r["mode"], r["method"]): r for r in table("summary")}
    cases = table("pairs")
    long = data["long", "original"]
    fig = plt.figure(figsize=(12.4, 6.6), facecolor="white")
    fig.text(
        0.055, 0.907, "R183    增量补点对规划开销与飞行结果的影响", weight="bold", fontsize=21
    )
    fig.text(
        0.055,
        0.845,
        "完整 NAMP   /   64 个配对起点   /   每步至多 4,000 次动力学调用   /   16 步含风扰悬停",
        fontsize=12,
        color=SLATE,
    )
    ax = fig.add_axes([0.12, 0.305, 0.315, 0.385])
    ax2 = fig.add_axes([0.602, 0.305, 0.345, 0.385])
    for a in (ax, ax2):
        a.set_axisbelow(True)
        a.grid(axis="x", color=LIGHT, linewidth=0.7)
        a.spines[:].set_visible(False)
        a.tick_params(axis="both", length=0, pad=6)
    fig.text(0.055, 0.749, "同一状态下，每步规划 CPU 时间", fontsize=14, weight="bold")
    fig.text(0.528, 0.749, "每档 64 次闭环的实际结果", fontsize=14, weight="bold")
    ends = ["ok", "cpu", "calls", "exit"]
    colors = [TEAL, ORANGE, GREY, SLATE]
    rows = [(m, k) for m in ("main", "long") for k in ("original", "incremental")]
    ys = [3.45, 2.56, 1.15, 0.26]
    for i, ((m, k), y) in enumerate(zip(rows, ys, strict=True)):
        r = data[m, k]
        t = float(r["shared_cpu"])
        col = [SLATE, TEAL][i % 2]
        ax.barh(y, t, color=col, height=0.64)
        ax.text(t + 0.025, y, f"{t:.3f}", va="center", color=col, weight="bold", fontsize=10)
        left = 0
        for key, color in zip(ends, colors, strict=True):
            count = int(r[key])
            if count:
                ax2.barh(y, count, left=left, color=color, height=0.64)
                ax2.text(
                    left + count / 2,
                    y,
                    str(count),
                    va="center",
                    ha="center",
                    color=INK if color == GREY else "white",
                    weight="bold",
                    fontsize=9,
                )
                left += count
        assert left == 64
    for a in [ax, ax2]:
        a.set_yticks(ys, ["1.5 秒 原版", "增量版", "3 秒 原版", "增量版"])
        a.set_ylim(-0.3, 4)
    ax.set_xlim(0, 1.55)
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_xlabel("秒 / 已共同完成的决策")
    ax2.set_xlim(0, 64)
    ax2.set_xticks(range(0, 65, 16))
    ax2.legend(
        handles=[
            Patch(facecolor=c, label=label)
            for c, label in zip(colors, ["成功", "超时", "调用耗尽", "越界"], strict=True)
        ],
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.47, -0.09),
        columnspacing=1,
        handlelength=1,
        fontsize=10,
    )
    bottom = Counter(
        {m: sum(int(r["shared"]) for r in cases if r["mode"] == m) for m in ("main", "long")}
    )
    assert bottom["long"] == int(long["shared"])
    fig.text(
        0.055,
        0.117,
        f"两版在 1.5 秒和 3 秒下分别共同完成 {bottom['main']} 和 {bottom['long']} 次决策，候选价值与最终动作逐项一致。",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.064,
        "左图按共同决策加权，未完成的步骤不进入耗时均值。右图保留全部起点，每个回合只计一次最终结果。",
        color=SLATE,
        fontsize=10,
    )
    fig.savefig(ROOT / "hover.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()

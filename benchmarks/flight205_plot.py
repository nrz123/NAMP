"""Display fixed first-jump checks separately from autonomous flight outcomes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from benchmarks.flight204_plot import records

ROOT = Path(__file__).resolve().parents[1] / "portability205"


def plot(root):
    cases = {r["condition"]: r for r in records(root / "mechanism.csv") if r["arm"] == "guard"}
    data = {r["arm"]: r for r in records(root / "summary.csv") if r["subset"] == "all"}
    ink, gray, teal, orange, muted, blue = (
        "#112e41",
        "#506979",
        "#037768",
        "#c3532e",
        "#d6e2eb",
        "#4268ac",
    )
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "axes.unicode_minus": False,
            "xtick.color": gray,
            "ytick.color": ink,
        }
    )
    fig = plt.figure(figsize=(12.4, 8.35), facecolor="white")
    fig.text(
        0.055, 0.939, "R205   粗尺度能走多远，飞行器能否到达终点？", fontsize=21, weight="bold"
    )
    fig.text(
        0.055,
        0.89,
        "固定翻倍检验被阻断的路径，独立闭环飞行检验动作选择的后果。",
        fontsize=12,
        color=gray,
    )
    fig.text(
        0.055,
        0.827,
        "01   在 C 格被判失败的路径，加入后继证据后能走到哪里？",
        size=14,
        weight="bold",
    )
    a = fig.add_axes([0.267, 0.601, 0.67, 0.193])
    names = ("进入 C 且未终止", "继续推演到下一普通格", "实际回放也匹配这两跳")
    fields = ("live_match", "after_c", "physical_after_c")
    for i, (tag, label, color) in enumerate(
        [("old_blocked_c", "旧样本", blue), ("fixed_blocked_c", "新样本", teal)]
    ):
        row = cases[tag]
        n = int(row["aac"])
        ys = np.arange(3)[::-1] + 0.17 - 0.34 * i
        values = [int(row[k]) for k in fields]
        a.barh(ys, np.array(values) / n, height=0.28, color=color, label=label)
        for y, v in zip(ys, values):
            a.text(
                v / n - 0.016,
                y,
                f"{label}   {v} / {n}",
                va="center",
                ha="right",
                color="white",
                size=10,
                weight="bold",
            )
    a.set(xlim=(0, 1.005), yticks=[2, 1, 0], yticklabels=names, xticks=[])
    fig.text(
        0.055,
        0.552,
        "两组名单由保护起点并屏蔽纯停止候选的基准确定。图中放行组保留纯停止候选，回放时保持各粗边代表动作直至离格。",
        color=gray,
        size=10,
    )
    fig.text(
        0.055, 0.475, "02   自主选择粗化方向时，各组的首决策和实际终局", size=14, weight="bold"
    )
    arms = ("fine", "base", "root", "guard", "root_mask", "guard_mask")
    labels = (
        "仅细层",
        "原版中心判定",
        "仅保护起点",
        "保护起点及后继",
        "仅保护起点 + 屏蔽",
        "起点及后继 + 屏蔽",
    )
    y = np.arange(len(arms))[::-1]
    b = fig.add_axes([0.21, 0.113, 0.265, 0.283])
    d = fig.add_axes([0.545, 0.113, 0.393, 0.283])
    vals = np.array([float(data[k]["best_span"]) for k in arms])
    b.barh(y, vals, height=0.57, color=[blue, blue, blue, teal, blue, teal])
    b.set(xlim=(0, vals.max() * 1.23), yticks=y, yticklabels=labels, xticks=[])
    for j, v in zip(y, vals):
        b.text(v + 0.06, j, f"{v:.2f}", va="center", size=10)
    b.set_title("最长匹配前缀  /  物理步", fontsize=11, loc="left", pad=9, color=gray)
    start = np.zeros(len(y))
    for k, color in zip(("success", "unsafe", "timeout"), (teal, orange, muted)):
        counts = np.array([int(data[arm][k]) for arm in arms])
        d.barh(y, counts, left=start, height=0.57, color=color)
        for j, s, v in zip(y, start, counts):
            d.text(
                s + v / 2,
                j,
                str(v),
                ha="center",
                va="center",
                color=ink if k == "timeout" else "white",
                size=10,
                weight="bold",
            )
        start += counts
    assert np.all(start == 448)
    d.set(yticks=[], xticks=[], xlim=(0, 448))
    d.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip((teal, orange, muted), ("成功", "越界", "超时"))
        ],
        loc="lower left",
        bbox_to_anchor=(0, 1.018),
        borderaxespad=0,
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    for ax in (a, b, d):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=10)
    fig.text(
        0.055,
        0.053,
        "每组 448 条配对飞行，使用相同的续训后存档。每物理步 0.15 秒。最长匹配前缀取各轮各尺度最大值，再对起点求均值。",
        size=10,
        color=gray,
    )
    fig.savefig(root / "overview.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    plot(ap.parse_args().root)

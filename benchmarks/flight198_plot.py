"""Plot the measured R198 time, feedback and goal outcomes."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root=Path(__file__).resolve().parents[1] / "portability198"):
    def rows(name):
        with (root / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    stats = rows("summary")
    paths = [
        s
        for s in rows("motion")
        if s["chart"].startswith("level")
        and s["physics"] == "nominal"
        and s["distance"] == "all"
    ]
    train = [x for x in rows("training") if x["subset"] == "all"]
    colors = ["#26445A", "#087F76", "#BE5725"]
    ink = "#132E44"
    muted = "#506779"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
        }
    )
    fig = plt.figure(figsize=(14, 6.35), facecolor="white")
    fig.text(
        0.04,
        0.915,
        "R198   粗层没有稳定跨越多个物理步，更多训练反馈也未带来更高成功率",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.845,
        "沿用 R197 飞行器与三档终点，48 个新起点配对。每个控制步为 0.15 秒，最多 16 步。",
        fontsize=11.5,
        color=muted,
    )
    fig.text(0.04, 0.73, "真实轨迹每次离格的平均步数", size=13.5, weight="bold")
    fig.text(0.375, 0.73, "训练方向对照中有效样本占比", size=13.5, weight="bold")
    fig.text(0.702, 0.73, "实际成功次数（每档 48 次）", size=13.5, weight="bold")
    a, b, c = [fig.add_axes([x, 0.244, 0.261, 0.349]) for x in (0.064, 0.397, 0.718)]
    for ax in (a, b, c):
        ax.grid(axis="y", color="#DFE6EC")
        ax.tick_params(pad=5)
    x = np.arange(4)
    for i, (tag, label) in enumerate([("cell", "十二维格"), ("xyz", "仅位置")]):
        v = [float(r[tag + "_mean"]) for r in paths]
        bars = a.bar(x + (i - 0.5) * 0.394, v, 0.36, color=colors[i], label=label)
        a.bar_label(bars, fmt="%.2f", fontsize=9, padding=2, color=colors[i])
    a.set(
        xticks=x,
        xticklabels=["细层", "粗一", "粗二", "粗三"],
        yticks=[0, 0.5, 1, 1.5],
        ylim=(0, 1.65),
    )
    labels = ["原采样", "首次优先", "差异备选"]
    for i, (tag, label) in enumerate([("rate", "触发更新"), ("stable_rate", "复测同向")]):
        v = [100 * float(r[tag]) for r in train]
        bars = b.bar(np.arange(3) + (i - 0.5) * 0.38, v, 0.345, color=colors[i], label=label)
        b.bar_label(bars, fmt="%.1f", fontsize=10, padding=2, color=colors[i])
    b.set(
        xticks=range(3),
        xticklabels=labels,
        yticks=[0, 10, 20, 30],
        yticklabels=["0", "10%", "20%", "30%"],
        ylim=(0, 32),
    )
    for i, (tag, label) in enumerate(zip(("standard", "first", "apart"), labels, strict=True)):
        v = [int(r["success"]) for r in stats if r["arm"] == tag and r["distance"] != "all"]
        bars = c.bar(np.arange(3) + (i - 1) * 0.269, v, 0.247, color=colors[i], label=label)
        c.bar_label(bars, fontsize=10, padding=1, color=colors[i])
    c.set(
        xticks=range(3),
        xticklabels=["1.2 m", "2.4 m", "3.6 m"],
        yticks=[0, 12, 24, 36, 48],
        ylim=(0, 53),
    )
    for ax, n in [(a, 2), (b, 2), (c, 3)]:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            frameon=False,
            ncol=n,
            fontsize=10,
            handlelength=1,
            handletextpad=0.45,
            columnspacing=1.1,
        )
    fig.text(
        0.04,
        0.117,
        "离格步数由同一批飞行轨迹投影得到，末尾未离格的片段单列。位置视图仅用于测量。",
        color=muted,
    )
    fig.text(
        0.04,
        0.063,
        "差异备选组在首次粗化时，从原 PUCT 入围候选中挑选与主方向差异最大的备选。复测同向要求两次风扰下的回报差均非零且同号。",
        color=muted,
    )
    fig.savefig(root / "comparison.png", dpi=148)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Build the horizon, resource and drift chart entirely from the audited tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(folder=Path(__file__).resolve().parents[1] / "portability196"):
    def rows(name):
        with (folder / (name + ".csv")).open() as f:
            return [r for r in csv.DictReader(f) if r["panel"] == "all"]

    data = {r["arm"]: r for r in rows("summary")}
    drift = rows("drift")
    arms = list(data)
    ink, muted, teal, orange, grid = "#132F43", "#536E81", "#007666", "#B34F27", "#DEE7EC"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": ink,
            "axes.titlesize": 14,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(13.2, 8.5), facecolor="white")
    fig.text(0.045, 0.941, "R196    粗层近邻外推能预测多远？", size=21, weight="bold")
    fig.text(
        0.045,
        0.896,
        f"MuJoCo 六自由度悬停    /    {data['base']['cases']} 个配对起点    /    细层与粗层分别限制深度    /    每步 4,000 对动力学预测、1.5 秒 CPU",
        color=muted,
    )
    left = fig.add_axes([0.171, 0.447, 0.39, 0.33])
    right = fig.add_axes([0.620, 0.447, 0.335, 0.33])
    y = np.arange(len(arms))
    names = [
        "12 / 12   原基准",
        "12 / 12   关",
        "12 / 12   开",
        "8 / 12   关",
        "8 / 12   开",
        "6 / 12   关",
        "6 / 12   开",
        "6 / 24   开",
    ]
    left.set_yticks(y, names)
    left.set_xlim(5.45, 8.95)
    left.set_xticks(np.arange(6, 9))
    right.set_yticks([])
    left.set_title("首步决策的最长预测时域（步）", loc="left", pad=33)
    right.set_title("每步计算量相对原基准的变化", loc="left", pad=33)
    for ax in left, right:
        ax.set_ylim(len(y) - 0.45, -0.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=grid)
        for k in (0.5, 2.5, 4.5):
            ax.axhline(k, c=grid, lw=1)
    right.axvline(0, color=ink, lw=0.8)
    for j, a in enumerate(arms):
        r = data[a]
        end, checked = float(r["raw"]), float(r["mode"])
        left.plot([checked, end], [j, j], color="#bdccd6", lw=3)
        for x, col, off, align, desc in (
            (checked, teal, -0.065, "right", "动力学重放匹配"),
            (end, muted, 0.065, "left", "建链记录"),
        ):
            left.scatter([x], [j], s=42, zorder=3, color=col, label=desc if j == 0 else None)
            left.text(x + off, j, f"{x:.2f}", size=10, va="center", ha=align, color=col)
        for col, dy, m, desc in (
            (teal, -0.18, "save_calls", "动力学预测"),
            (orange, 0.18, "save_cpu", "CPU"),
        ):
            x = -float(r[m]) * 100 or 0.0
            right.barh(j + dy, x, height=0.28, color=col, label=desc if j == 0 else None)
            if j:
                right.text(
                    x + (0.65 if x >= 0 else -0.65),
                    j + dy,
                    f"{x:+.1f}%" if x else "0.0%",
                    va="center",
                    ha="left" if x >= 0 else "right",
                    size=9,
                    color=col,
                )
    right.set_xlim(-34, 24)
    right.set_xticks([-30, -20, -10, 0, 10, 20], ["−30%", "−20%", "−10%", "0", "+10%", "+20%"])
    for ax in (left, right):
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.005),
            frameon=False,
            ncol=2,
            borderaxespad=0,
            fontsize=10,
        )
    bottom = fig.add_axes([0.084, 0.124, 0.45, 0.205])
    bottom.set_title("同一批外推路径的累计位置误差（米）", loc="left", pad=14)
    bottom.grid(axis="y", c=grid)
    bottom.set_axisbelow(True)
    bottom.set_xticks([1, 2, 3], ["外推第 1 步", "第 2 步", "第 3 步"])
    bottom.set_xlim(0.8, 3.8)
    bottom.set_ylim(bottom=0)
    for a, c, name in (("on8", teal, "8 / 12"), ("on6", orange, "6 / 12")):
        seq = [r for r in drift if r["arm"] == a and r["fixed"] == "3"]
        vals = [float(r["position"]) for r in seq]
        bottom.plot(
            [1, 2, 3],
            vals,
            marker="o",
            lw=2.3,
            color=c,
            label=f"{name}    {seq[0]['paths']} 条",
        )
    bottom.relim()
    bottom.autoscale(axis="y")
    bottom.set_ylim(0, bottom.get_ylim()[1] * 1.18)
    bottom.legend(frameon=False, loc="upper left", fontsize=10)
    fig.text(0.620, 0.348, "如何读图", fontsize=14, weight="bold")
    fig.text(0.620, 0.29, "每轮取各尺度的最长前缀，再对起点求平均。", color=muted)
    fig.text(0.620, 0.241, "外推段以最大概率后继及其最大贡献来源动作重放。", color=muted)
    fig.text(0.620, 0.192, "左下只比较能连续测量三步的路径，保留失配后的偏移。", color=muted)
    fig.text(0.620, 0.143, "位置误差按相对起始点的位移计算，不含初始量化偏差。", color=muted)
    fig.text(
        0.045,
        0.037,
        "离线重放不向控制器提供未来信息。实际飞行每步重新规划，另按 16 步内是否越界或超预算计成功。",
        color=muted,
        fontsize=10,
    )
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

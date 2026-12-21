"""Optional R192 figure. Use matplotlib and Noto Sans CJK."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).resolve().parents[1] / "portability192"

    def rows(name):
        with (directory / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    stats = {(r["group"], r["arm"]): int(r["ok"]) for r in rows("summary")}
    data = [r for r in rows("levels") if r["arm"] == "full"]
    ink, blue, grey, teal, orange = "#132643", "#1864af", "#728399", "#007f71", "#b54718"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "text.color": ink,
            "font.size": 11,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cbd8e4",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.unicode_minus": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.75))
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.22, top=0.69, wspace=0.24)
    fig.text(0.05, 0.91, "R192    粗细层共享价值提高了悬停成功率", fontsize=20, weight="bold")
    fig.text(
        0.05,
        0.835,
        "两批各 64 个配对起点    /    每步最多 4,000 次动力学预测、1.5 秒 CPU    /    连续 16 步未越界计成功",
        color="#435773",
    )
    for ax, title in ((a, "闭环成功数（每组 64 次）"), (b, "首步各尺度的严格重放长度（步）")):
        ax.set_title(title, loc="left", pad=16, color=ink, weight="bold", fontsize=13)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4eb", linewidth=0.75)
    for i, (name, arm, color) in enumerate(
        [
            ("隔离粗细层", "split", grey),
            ("完整 NAMP", "full", blue),
            ("固定方向", "fixed", teal),
        ]
    ):
        heights = [stats[g, arm] for g in ("initial", "replication")]
        bars = a.bar(
            np.arange(2) + 0.246 * (i - 1), heights, width=0.215, color=color, label=name
        )
        a.bar_label(bars, padding=2, fontsize=11, color=color)
    a.set_xticks([0, 1], ["第一批", "独立复核"])
    a.set_ylim(0, 70)
    a.set_yticks([0, 16, 32, 48, 64])
    a.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=10,
        handlelength=1,
    )
    for k, color, title, dy in [
        ("shadow", orange, "仅撤除格中心锚点判定", 0.35),
        ("strict", blue, "实际建链", -0.66),
    ]:
        y = [float(r[k]) for r in data]
        b.plot(range(4), y, "o--" if k == "shadow" else "o-", color=color, lw=2.2, label=title)
        for i, v in enumerate(y):
            b.text(i, v + dy, f"{v:.2f}", color=color, ha="center", fontsize=10)
    b.set_xticks(range(4), ["细层", "粗层 1", "粗层 2", "粗层 3"])
    b.set_xlim(-0.25, 3.25)
    b.set_ylim(0, 8.65)
    b.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=10
    )
    fig.text(
        0.05,
        0.034,
        "右图使用第一批 256 轮首步迭代。虚线仅重放已选规律，保留物理失败事件，未用于执行或闭环成功率统计。",
        color="#435773",
        fontsize=10,
    )
    fig.savefig(directory / "evidence.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

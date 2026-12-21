"""用已核验的配对表绘制同格长对照结果。"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1] / "portability182"
NAVY = "#122f45"
FINE = "#057e79"
FULL = "#b64418"
GRAY = "#50677a"
MODES = ("main", "long")
SCALES = ("fine", "full")


def read_table(key):
    with (ROOT / f"{key}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def caption(ax, title, subtitle):
    ax.text(0, 1.25, title, fontsize=14, weight="bold", transform=ax.transAxes, color=NAVY)
    ax.text(0, 1.09, subtitle, fontsize=10, transform=ax.transAxes, color=GRAY)


def bars(ax, data, labels, upper, fmt):
    x = np.arange(len(labels))
    for j, col in enumerate((FINE, FULL)):
        b = ax.bar(x + (j - 0.5) * 0.37, data[j], 0.33, color=col)
        ax.bar_label(
            b, fmt=fmt, label_type="edge", padding=3, fontsize=10, color=col, weight="bold"
        )
    ax.set_xticks(x, labels)
    ax.set_ylim(0, upper)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ea", linewidth=0.75)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#97abb7")


def plot():
    rows = {(r["mode"], r["arm"]): r for r in read_table("summary") if r["panel"] == "all64"}
    both = {
        r["metric"]: r
        for r in read_table("paired")
        if r["mode"] == "main" and r["panel"] == "all64" and r["subset"] == "both"
    }

    def measured(k):
        return [[float(rows[m, "auto_" + s][k]) for m in MODES] for s in SCALES]

    def selected(keys):
        return [[float(both[k][s]) for k in keys] for s in SCALES]

    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "text.color": NAVY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "font.size": 10,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
    fig.subplots_adjust(left=0.085, right=0.95, top=0.75, bottom=0.15, wspace=0.27, hspace=0.79)
    fig.text(
        0.055,
        0.923,
        "R182   同一初始格长下，多尺度粗化带来了什么？",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.872,
        "六自由度飞行器悬停   /   64 个配对场景   /   自适应格长 H   /   每步最多 4,000 次动力学调用",
        color=GRAY,
        fontsize=11,
    )
    fig.legend(
        handles=[Patch(color=FINE, label="纯细尺度"), Patch(color=FULL, label="完整 NAMP")],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.97),
        ncol=2,
        fontsize=11,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.4,
    )
    a, b, c, d = axes.flatten()
    timed = ["1.5 秒", "3.0 秒"]
    caption(a, "A   闭环成功数", "每组 64 次测试，超时和越界均计失败")
    bars(a, measured("ok"), timed, 1.32 * max(max(v) for v in measured("ok")), "%.0f")
    caption(b, "B   首决策节点展开次数", "计入中间建图和重复扩散，包含未完成的尝试")
    bars(b, measured("nodes"), timed, 1950, "%.1f")
    caption(c, "C   链的名义深度", "1.5 秒内双方都交付首动作，平均步数")
    bars(c, selected(["raw"]), ["最粗可用层"], 5.5, "%.3f")
    caption(d, "D   动力学可重放前缀", "与 C 同一子集，平均步数。纵轴单独缩放")
    bars(
        d, selected(["strict", "executed"]), ["来源细格一致", "另要求首控制一致"], 0.175, "%.4f"
    )
    fig.text(
        0.055,
        0.052,
        f"下排仅含双方均按时完成首决策的 {both['raw']['n']} 对场景。严格前缀逐步核对来源格点、预测后继和事件，按完整迭代取平均。",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(ROOT / "hover.png", dpi=165)


if __name__ == "__main__":
    plot()

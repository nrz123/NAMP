"""Generate the descriptive R195 figure from the verified tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parents[1] / "portability195"
    with (directory / "summary.csv").open() as f:
        panels = {(r["panel"], r["arm"]): r for r in csv.DictReader(f)}
    ink, base, gray, green = "#17334b", "#4d6c87", "#a8b8c5", "#007566"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig, axes = plt.subplots(1, 4, figsize=(13.7, 6.1))
    fig.subplots_adjust(left=0.151, right=0.96, top=0.75, bottom=0.21, wspace=0.31)
    fig.text(0.046, 0.903, "R195    细层少算几步，粗层能补回多少？", weight="bold", fontsize=21)
    fig.text(
        0.047,
        0.826,
        "192 个配对起点    ·    128 个历史起点及 64 个新起点合计    ·    每步 4,000 对动力学预测与 1.5 秒 CPU 上限",
        color=base,
    )
    order = ("base", "cut8", "bridge8", "cut6", "bridge6", "lateCut", "lateBridge")
    labels = [
        "基准  12 / 12",
        "全程  8 / 8",
        "全程  8 / 12",
        "全程  6 / 6",
        "全程  6 / 12",
        "后段  8 / 8",
        "后段  8 / 12",
    ]
    y = [0, 1.5, 2.5, 4, 5, 6.5, 7.5]
    for j, (ax, (key, title, fmt)) in enumerate(
        zip(
            axes,
            [
                ("step_calls", "预测对数 / 步", ".1f"),
                ("step_ms", "CPU 毫秒 / 步", ".1f"),
                ("hit", "首选命中 / 192", ".0f"),
                ("ok", "悬停成功 / 192", ".0f"),
            ],
            strict=True,
        )
    ):
        vals = [float(panels["all", a][key]) for a in order]
        end = 192 if key == "ok" else max(vals)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=13, pad=12)
        ax.set_xlim(0, 1.28 * end)
        ax.set_ylim(8.15, -0.65)
        ax.set_yticks(y, labels if j == 0 else [""] * len(y))
        ax.set_xticks([])
        ax.barh(y, vals, height=0.59, color=[base] + [gray, green] * 3)
        ax.vlines(vals[0], 0.72, 7.92, ls="--", color=ink, alpha=0.60, lw=1)
        for loc, val in zip(y, vals, strict=True):
            ax.text(
                val + 0.036 * end,
                loc,
                format(val, fmt),
                va="center",
                fontsize=11,
                bbox=dict(fc="white", ec="none", pad=0.08),
            )
        for loc in (0.75, 3.25, 5.75):
            ax.axhline(loc, color="#dee5ec", lw=0.9)
    fig.text(
        0.047,
        0.115,
        "左侧数值为细层 / 粗层深度上限。灰色表示同时截断，绿色表示保留粗层 12 步上限，虚线标记原基准。",
        color=base,
    )
    fig.text(
        0.047,
        0.059,
        "后段方案从第 9 次决策开始调整深度，首步与基准相同。首选命中按 17 个代表行为的实际折扣回报判断。",
        color=base,
    )
    fig.savefig(directory / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

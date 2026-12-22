"""Render fixed-chain outcomes separately from closed-loop results."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1] / "portability204"


def records(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot(root):
    fixed = {r["arm"]: r for r in records(root / "mechanism.csv") if r["condition"] == "fixed"}
    flights = {r["arm"]: r for r in records(root / "summary.csv") if r["subset"] == "all"}
    ink, slate, light, teal, blue, rust = (
        "#132F42",
        "#4f6673",
        "#e8eef1",
        "#00766C",
        "#395B9D",
        "#BB582F",
    )
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "axes.unicode_minus": False,
            "xtick.color": slate,
            "ytick.color": ink,
        }
    )
    fig = plt.figure(figsize=(12.8, 8.0))
    fig.text(0.037, 0.942, "R204    从两步合一到实际飞行", fontsize=21, weight="bold")
    count = int(fixed["base"]["aac"])
    fig.text(
        0.038,
        0.88,
        f"固定首次翻倍   |   {count} 条 A → A → C 细链的首个粗层结果",
        fontsize=14,
        weight="bold",
    )
    ax = fig.add_axes([0.183, 0.605, 0.765, 0.236])
    colors = [teal, rust, "#344D63", "#859AAB", "#E1C581"]
    labels = ["到达 C 且未终止", "到达 C 后判失败", "起点判失败", "选中停止行", "其他去向"]

    def clean(ax):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=9)

    clean(ax)
    for i, arm in enumerate(["base", "root", "root_mask"]):
        z = fixed[arm]
        vals = [
            int(z[k]) for k in ("live_match", "matched_failure", "blocked_aac", "stopped_aac")
        ]
        vals.append(count - sum(vals))
        x = 0
        for j, n in enumerate(vals):
            if n:
                ax.barh(i, n, left=x, height=0.65, color=colors[j])
                if n > count * 0.04:
                    ax.text(
                        x + n / 2,
                        i,
                        str(n),
                        color="white",
                        ha="center",
                        va="center",
                        weight="bold",
                    )
                else:
                    ax.text(x + n + 1, i, str(n), color=slate, va="center")
            x += n
    ax.set_yticks(range(3), ["原版", "保护起点", "保护起点＋屏蔽停止行"])
    ax.set_xticks([])
    ax.set_xlim(0, count)
    ax.invert_yaxis()
    ax.legend(
        handles=[Patch(color=c, label=t) for c, t in zip(colors, labels)],
        loc="upper left",
        bbox_to_anchor=(-0.01, -0.015),
        frameon=False,
        ncol=5,
        fontsize=10,
        handlelength=1.1,
        columnspacing=1.55,
    )
    n = flights["base"]["n"]
    fig.text(0.038, 0.471, f"自主粗化   |   每组 {n} 条配对飞行", fontsize=14, weight="bold")
    arms = ("fine", "base", "root", "root_mask", "plain", "root_plain")
    names = [
        "仅细层",
        "原版",
        "保护起点",
        "保护起点＋屏蔽停止行",
        "关闭外推",
        "保护起点＋关闭外推",
    ]
    y = np.arange(len(arms))
    for pos, key, title in (
        (0.183, "best_span", "首决策最长匹配时间（物理步）"),
        (0.61, "success", "实际飞行成功率"),
    ):
        bx = fig.add_axes([pos, 0.121, 0.309, 0.249])
        clean(bx)
        bx.set_title(title, loc="left", pad=12, weight="bold", fontsize=11.5, color=ink)
        bx.set_axisbelow(True)
        bx.grid(axis="x", color=light)
        vals = np.array([float(flights[a][key]) for a in arms])
        if key == "success":
            vals = vals * 100 / int(n)
        limit = max(5 if key == "best_span" else 45, np.ceil(max(vals) * 1.12))
        bx.set_xlim(0, limit)
        bx.set_ylim(-0.45, len(arms) - 0.55)
        bx.set_yticks(y, names if key == "best_span" else [""] * len(arms))
        bx.invert_yaxis()
        bx.barh(y, vals, color=[slate, teal, blue, blue, blue, blue], height=0.59)
        for k, v in enumerate(vals):
            s = f"{v:.2f}" if key == "best_span" else f"{v:.1f}%"
            bx.text(v + 0.014 * limit, k, s, va="center", fontsize=10, color=ink)
    fig.text(
        0.038,
        0.027,
        "最长匹配时间按首次出格核验，目标格和终止事件都需一致。上图只记录第一次粗化，下图保留完整闭环。",
        color=slate,
        fontsize=10,
    )
    fig.savefig(root / "span.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    plot(ap.parse_args().root)

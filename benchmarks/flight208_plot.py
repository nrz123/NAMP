"""R208. 区分筛选和独立复验，并将任务成败与停层计数放在一起。"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.flight208 import ROOT

NAVY = "#132f46"
TEAL = "#007667"
GOLD = "#ac541b"
GRAY = "#51687a"
LIGHT = "#e2e9ed"


def rows(root, name):
    with (root / f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def plot(root):
    stats = {(r["split"], r["cohort"], r["mode"]): r for r in rows(root, "summary")}
    deltas = {
        (r["split"], r["cohort"], r["right"]): r
        for r in rows(root, "paired")
        if r["left"] == "k2"
    }
    names = {"full": "原版", "k2": "两坐标即停", "fine": "纯细层"}
    palette = {"full": NAVY, "k2": TEAL, "fine": GOLD}
    tasks = {
        "near": "1.2 米顺向",
        "middle": "2.4 米顺向",
        "forward": "3.6 米顺向",
        "still": "3.6 米静止",
        "cross": "3.6 米横向",
        "reverse": "3.6 米反向",
        "farther": "4.5 米顺向",
    }
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "axes.unicode_minus": False,
            "text.color": NAVY,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": NAVY,
        }
    )
    fig = plt.figure(figsize=(13.2, 8.5), facecolor="white")
    fig.text(
        0.055,
        0.94,
        "R208   两个不同状态坐标出现后，是否值得停止继续粗化？",
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.895,
        "筛选组 64 个种子   /   独立复验 128 个种子   /   每个种子配对测试 7 个起点   /   每次控制上限 4,000 次预测、1.5 秒 CPU",
        color=GRAY,
    )
    fig.text(0.055, 0.815, "闭环成功率差", weight="bold", fontsize=15)
    fig.text(0.055, 0.773, "两坐标即停减对照，横线为 95% 配对区间", color=GRAY)
    ax = fig.add_axes([0.184, 0.465, 0.267, 0.253])
    limits = [0]
    labels = []
    for i, (s, m) in enumerate(
        [("screen", "full"), ("screen", "fine"), ("confirm", "full"), ("confirm", "fine")]
    ):
        r = deltas[s, "all", m]
        d, lo, hi = [float(r[k]) * 100 for k in ("success", "success_lo", "success_hi")]
        limits.extend([lo, hi])
        y = 3 - i
        color = TEAL if s == "confirm" else GRAY
        labels.append(("复验" if s == "confirm" else "筛选") + "  对" + names[m])
        ax.plot([lo, hi], [y, y], lw=2.8, c=color, solid_capstyle="round")
        ax.scatter(d, y, c=color, s=65, zorder=5)
        ax.text(
            d,
            y + 0.2,
            f"{d:+.2f}",
            ha="center",
            color=color,
            size=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
        )
    ax.axvline(0, lw=1.2, c=NAVY, ls="--")
    ax.axhline(1.5, lw=1, c=LIGHT)
    ax.set(
        xlim=(min(limits) - 0.8, max(limits) + 0.8),
        ylim=(-0.45, 3.6),
        xlabel="成功率差（百分点）",
    )
    ax.set_yticks(range(3, -1, -1), labels)
    ax.grid(axis="x", color=LIGHT, alpha=0.7)
    ax.set_axisbelow(True)
    keys = [("full", "原版"), ("k2", "两坐标即停"), ("fine", "纯细层")]
    fig.text(0.54, 0.815, "独立复验各任务成功率", weight="bold", fontsize=15)
    b = fig.add_axes([0.64, 0.258, 0.307, 0.439])
    for i, (m, label) in enumerate(keys):
        fig.text(0.54 + 0.128 * i, 0.767, "●  " + label, color=palette[m], weight="bold")
        for j, t in enumerate(tasks):
            r = stats["confirm", t, m]
            n = int(r["success"])
            rate = n / int(r["n"])
            y = 6 - j + 0.235 * (1 - i)
            b.barh(y, rate, 0.185, color=palette[m])
            b.text(rate + 0.018, y, str(n), va="center", color=palette[m], size=9)
    b.set_yticks(range(6, -1, -1), list(tasks.values()))
    b.set(ylim=(-0.55, 6.55), xlim=(0, 1.12), xticks=[0, 0.25, 0.50, 0.75, 1])
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.grid(axis="x", color=LIGHT)
    b.set_axisbelow(True)
    for a in (ax, b):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=8)
    fig.text(0.54, 0.177, "柱尾为成功场数，每项 128 场。横轴为成功率。", color=GRAY, size=10)
    fig.text(0.055, 0.326, "独立复验中，门槛在哪一层触发？", weight="bold", fontsize=14)
    r = stats["confirm", "all", "k2"]
    n = int(r["stops"])
    fig.text(
        0.055,
        0.27,
        f"细层  {int(r['after0']):,} 次      第一粗层  {int(r['after1']):,} 次      第二粗层  {int(r['after2']):,} 次",
    )
    fig.text(
        0.055,
        0.213,
        f"{int(r['same_xyz']) / n:.1%} 的停止记录中，锚点的三维位置坐标相同。",
        color=TEAL,
        weight="bold",
    )
    fig.text(0.055, 0.168, "各轮从细层重新计数。同一次飞行可触发多次。", color=GRAY, size=10)
    fig.add_artist(
        plt.Line2D([0.055, 0.943], [0.122, 0.122], color=LIGHT, transform=fig.transFigure)
    )
    fig.text(
        0.055,
        0.069,
        "成功要求仿真飞行器在 16 次控制内安全进入目标球。区间按训练流分层、以种子为单位重采样 10,000 次。筛选数据不并入复验。",
        color=GRAY,
        size=10.5,
    )
    fig.savefig(root / "overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    plot(parser.parse_args().root)

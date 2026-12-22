"""Rebuild the four descriptive panels from R206 CSVs. No control dependencies."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "portability206"
INK = "#14324b"
SLATE = "#4d667a"
BLUE = "#3466b1"
TEAL = "#087d77"
GOLD = "#b74b22"


def data(root, stem):
    with (root / f"{stem}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw(root):
    mpl.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "axes.unicode_minus": False,
        }
    )
    probe = {
        (r["cohort"], r["cap"]): r for r in data(root, "isolated") if r["case"] == "single"
    }
    accuracy = {r["source"]: r for r in data(root, "accuracy") if r["arm"] == "base12"}
    flights = {r["arm"]: r for r in data(root, "summary") if r["cohort"] == "all"}
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.7))
    fig.subplots_adjust(
        left=0.065, right=0.969, bottom=0.115, top=0.770, hspace=0.62, wspace=0.21
    )
    fig.text(0.05, 0.934, "R206    粗尺度的预测跨度与真实飞行表现", fontsize=21, weight="bold")
    fig.text(
        0.05,
        0.89,
        "上排仅保留一次跨格规律。下排使用完整自适应规划，保留原格点中心吸收判定。",
        fontsize=12,
        color=SLATE,
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#dce6ed", linewidth=0.9)
        ax.set_axisbelow(True)

    def label(ax, title, sub):
        ax.text(0, 1.22, title, transform=ax.transAxes, weight="bold", fontsize=14)
        ax.text(0, 1.10, sub, transform=ax.transAxes, color=SLATE, fontsize=10.5)

    def bars(ax, values, names, colors, ticks, limit, fmt):
        x = np.arange(len(ticks))
        width = 0.72 / len(values)
        for i, (v, name, color) in enumerate(zip(values, names, colors, strict=True)):
            rects = ax.bar(
                x + (i - (len(values) - 1) / 2) * width,
                v,
                width * 0.91,
                color=color,
                label=name,
            )
            ax.bar_label(
                rects, labels=[fmt.format(y) for y in v], padding=3, fontsize=10, color=color
            )
        ax.set_xticks(x, ticks)
        ax.set_ylim(0, limit)
        ax.legend(
            loc="upper left",
            frameon=False,
            ncol=len(values),
            handlelength=1.1,
            columnspacing=1.2,
            borderaxespad=0.05,
            fontsize=10,
        )

    labels = ["上限 4", "上限 8", "上限 12"]

    def section(k):
        return [probe[k, b] for b in ("4", "8", "12")]

    def values(rows, keys):
        return [[float(r[key]) for r in rows] for key in keys]

    a, b, c, d = axes.flat
    live = section("live")
    label(
        a,
        "A    单条规律的递归长度（跳）",
        f"{live[0]['n']} 个起点和落点均未被吸收的样本，统计均值",
    )
    bars(
        a,
        values(live, ("predicted", "state_hops", "axis_hops")),
        ["发出预测", "完整状态连续命中", "目标轴连续命中"],
        [INK, BLUE, TEAL],
        labels,
        10.8,
        "{:.2f}",
    )
    pos = section("live_forward")
    label(
        b, "B    向目标推进的距离（米）", f"其中 {pos[0]['n']} 个首次跨格朝向目标，排除失败终点"
    )
    bars(
        b,
        values(pos, ("axis_predicted_m", "axis_m")),
        ["预测的格中心跨度", "连续命中目标轴的真实推进"],
        [INK, TEAL],
        labels,
        4.4,
        "{:.2f}",
    )
    label(c, "C    粗层逐跳命中率", "原版上限 12，首决策各粗层按实际可回放的跳数统计")
    ticks = np.arange(1, 13)
    for key, desc, color in (
        ("axis", "目标轴", TEAL),
        ("xyz", "三维位置", GOLD),
        ("state", "完整状态", BLUE),
    ):
        y = [float(accuracy[f"coarse_{i}"][key + "_mean"]) for i in ticks]
        c.plot(ticks, y, "o-", color=color, label=desc, ms=4, lw=2)
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    c.set_yticks(np.arange(0, 1.01, 0.25))
    c.set_xticks(ticks)
    c.set_ylim(0, 1.09)
    c.legend(
        loc="upper right",
        frameon=False,
        ncol=3,
        handlelength=1.2,
        columnspacing=0.9,
        borderaxespad=0.2,
        fontsize=10,
    )
    label(
        d,
        "D    闭环飞行成功率",
        f"每组 {flights['fine']['n']} 场，纯细层成功率为 {float(flights['fine']['success']):.1%}",
    )
    vals = [
        [float(flights[f"{m}{i}"]["success"]) for i in (4, 8, 12)] for m in ("base", "restore")
    ]
    bars(
        d, vals, ["原版", "近邻恢复"], [INK, TEAL], labels, max(map(max, vals)) * 1.38, "{:.1%}"
    )
    d.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    d.set_yticks(np.arange(0, d.get_ylim()[1], 0.10))
    fig.text(
        0.053,
        0.039,
        "逐跳命中要求终止事件一致。后续跳允许前面出现误差，连续命中在首次失配时停止。各跳的可回放样本数不同。",
        fontsize=10.5,
        color=SLATE,
    )
    fig.savefig(
        root / "overview.png", dpi=154, facecolor="white", metadata={"Software": "R206"}
    )
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    draw(ap.parse_args().root)

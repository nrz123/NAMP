"""Render R194 paired summaries. Requires Matplotlib and Noto Sans CJK."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    directory = Path(__file__).resolve().parents[1] / "portability194"
    with (directory / "summary.csv").open(encoding="utf-8") as f:
        rows = {r["arm"]: r for r in csv.DictReader(f) if r["panel"] == "all"}
    ink, base, wide, gray, red = "#142c46", "#698098", "#007565", "#4d6277", "#a84922"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b3c2d0",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.unicode_minus": False,
        }
    )
    order = ("d12", "w12", "w14", "w16", "w24")
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.35))
    fig.subplots_adjust(
        left=0.065, right=0.97, top=0.795, bottom=0.15, hspace=0.61, wspace=0.18
    )
    fig.text(
        0.055,
        0.923,
        "R194    放宽格点上限后，推演更远，悬停成功数未增加",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.873,
        "128 个配对起点    ·    每步 4,000 对动力学预测与 1.5 秒 CPU 上限    ·    横轴为格点上限 / 深度上限",
        color=gray,
    )
    for ax, (key, title, limit, fmt) in zip(
        axes.flat,
        [
            ("fine_strict", "首步细层严格预测时域（步）", 12, ".2f"),
            ("mean_ms", "平均单步 CPU（毫秒）", None, ".1f"),
            ("hit", "首选代表行为命中最高回报（次）", None, ".0f"),
            ("ok", "安全完成 16 步悬停（次）", 128, ".0f"),
        ],
        strict=True,
    ):
        vals = [float(rows[a][key]) for a in order]
        ceiling = limit or max(vals) * 1.32
        ax.set_ylim(0, ceiling)
        ax.set_title(title, loc="left", pad=14, fontsize=13, weight="bold", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ef", lw=0.8)
        ax.set_xticks(x, ["10 / 12", "24 / 12", "24 / 14", "24 / 16", "24 / 24"])
        bars = ax.bar(x, vals, width=0.56, color=[base] + [wide] * 4)
        ax.bar_label(
            bars,
            labels=[format(y, fmt) for y in vals],
            padding=-20 if key == "mean_ms" else 4,
            color="white" if key == "mean_ms" else ink,
            bbox=None if key == "mean_ms" else dict(fc="white", ec="none", pad=0.15),
        )
        if key == "mean_ms":
            ref = float(rows["clock"][key])
            ax.axhline(ref, xmin=0.20, color=red, lw=1.5, ls="--", zorder=3)
            ax.text(
                0.99,
                0.97,
                f"放宽组同期原版 {ref:.1f} ms",
                color=red,
                ha="right",
                va="top",
                transform=ax.transAxes,
                fontsize=10,
            )
        if key == "ok":
            ax.set_yticks([0, 32, 64, 96, 128])
        if key == "hit":
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    fig.text(
        0.056,
        0.067,
        "严格时域要求来源、目标与事件连续匹配。行为命中按 17 个代表行为、固定首行为后统一重规划的回报判定。",
        color=gray,
        fontsize=10,
    )
    fig.text(
        0.056,
        0.035,
        "灰色为原格点上限，绿色为放宽后的独立对照。图中为两批合计的描述性统计，配对检验按批次另报。",
        color=gray,
        fontsize=10,
    )
    fig.savefig(directory / "depth.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

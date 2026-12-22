"""Paired seed-block intervals for both frozen-policy evaluations (optional)."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parents[1] / "portability202"


def plot(root):
    with (root / "paired.csv").open(encoding="utf-8") as stream:
        rows = {
            (r["left"], r["right"]): r for r in csv.DictReader(stream) if r["subset"] == "all"
        }
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.unicode_minus": False}
    )
    ink, muted, teal, orange = "#162e47", "#496376", "#006c70", "#b65517"
    arms = ("k1", "consecutive", "distinct2", "distinct3")
    labels = ["B　首次命中", "C　连续两轮", "D　累计两个", "E　累计三个"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.95))
    fig.subplots_adjust(left=0.154, right=0.976, top=0.715, bottom=0.196, wspace=0.21)
    fig.text(
        0.035,
        0.913,
        "R202   提前停止粗化对计算时间和成功率的影响",
        fontsize=17,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.036,
        0.848,
        "各策略减去同期原版 A 的配对差值   /   64 个种子 × 3 档距离",
        color=muted,
        fontsize=10.5,
    )
    series = (("", teal, "o", "共用 R201 存档"), ("trained_", orange, "D", "分别续训后"))
    handles = [
        Line2D([], [], marker=shape, color=color, lw=1.7, markersize=6, label=text)
        for _, color, shape, text in series
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.92),
        labelcolor=ink,
        fontsize=10,
    )
    for index, (key, title, better) in enumerate(
        [
            ("cpu_ms", "单次决策 CPU 时间差（毫秒）", "负值节省计算时间"),
            ("success_pp", "成功率差（百分点）", "正值表示成功率提高"),
        ]
    ):
        ax = axes[index]
        limits = []
        for y, m in enumerate(arms):
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#f1f6f9", zorder=0)
            for j, (prefix, color, shape, _) in enumerate(series):
                r = rows[prefix + m, prefix + "fixed"]
                lo, v, hi = [float(r[key + suffix]) for suffix in ("_lo", "", "_hi")]
                limits.extend([lo, hi])
                center = y + (j - 0.5) * 0.32
                ax.hlines(center, lo, hi, lw=1.8, color=color, zorder=3)
                ax.scatter(
                    [v],
                    [center],
                    s=43,
                    marker=shape,
                    color=color,
                    edgecolors="white",
                    linewidths=0.7,
                    zorder=4,
                )
        ax.axvline(0, lw=1.1, color=ink, alpha=0.75)
        step = 5 if max(limits) - min(limits) > 13 else 2
        a = step * np.floor(min(0, min(limits)) / step)
        b = step * np.ceil(max(0, max(limits)) / step)
        ax.set_xticks(np.arange(a, b + step, step))
        ax.set_xlim(a - 0.28 * step, b + 0.28 * step)
        ax.set_title(title, pad=12, color=ink, fontsize=12, weight="bold")
        ax.set_ylim(len(arms) - 0.5, -0.5)
        ax.set_yticks(range(len(arms)), labels if not index else [""] * 4)
        ax.tick_params(length=0, pad=8, labelcolor=muted)
        ax.grid(axis="x", color="#d5e1e8", lw=0.65)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(better, labelpad=6, fontsize=10, color=muted)
    fig.text(
        0.035,
        0.035,
        "横线为按训练流分层、按种子配对重采样的 95% 区间。区间跨越 0 时，当前数据仍允许两个方向的差异。",
        color=muted,
        fontsize=9,
    )
    fig.savefig(root / "paired.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=BASE)
    plot(ap.parse_args().root)

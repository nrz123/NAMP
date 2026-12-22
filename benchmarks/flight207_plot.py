"""Reproduce the R207 Chinese overview from the audited tables."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "portability207"
INK = "#14324b"
SLATE = "#4d667a"
BLUE = "#3466b1"
TEAL = "#007b72"
GOLD = "#b74b22"
PALE = "#91a7bc"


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
    flights = {(r["cohort"], r["arm"]): r for r in data(root, "summary")}
    effects = {(r["cohort"], r["control"]): r for r in data(root, "effects")}
    accuracy = {(r["group"], r["arm"]): r for r in data(root, "extra_accuracy")}
    flip = {r["metric"]: r for r in data(root, "switch")}
    n = int(flip["command"]["n"])
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    fig.subplots_adjust(
        left=0.067, right=0.97, bottom=0.132, top=0.778, hspace=0.74, wspace=0.22
    )
    fig.text(
        0.05,
        0.926,
        "R207    粗尺度能否把远处的目标转化为更好的动作？",
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.05,
        0.878,
        "独立闭环按起点分组。单次替换沿用完整策略的同一真实状态和风扰，仅改变当前指令，之后恢复完整规划。",
        color=SLATE,
        fontsize=12,
    )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#dce6ed", linewidth=0.9)
        ax.set_axisbelow(True)

    def label(ax, title, sub):
        ax.text(0, 1.25, title, transform=ax.transAxes, weight="bold", fontsize=14)
        ax.text(0, 1.12, sub, transform=ax.transAxes, color=SLATE, fontsize=10.6)

    def columns(ax, groups, series, *, rates=False, counts=False):
        x = np.arange(len(groups))
        w = 0.76 / len(series)
        largest = 0
        for j, (name, color, vals) in enumerate(series):
            y = [a / b if b else 0 for a, b in vals]
            largest = max(largest, max(y))
            bars = ax.bar(
                x + (j - (len(series) - 1) / 2) * w, y, w * 0.89, label=name, color=color
            )
            ax.bar_label(
                bars,
                labels=[
                    (f"{a}/{b}" if b else "—") if rates and not counts else str(a)
                    for a, b in vals
                ],
                padding=4,
                fontsize=10,
                color=INK,
            )
        ax.set_xticks(x, groups)
        ax.set_ylim(0, max(0.1, largest) * 1.31)
        if rates:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.50, 1.085),
            ncol=len(series),
            fontsize=10,
            frameon=False,
            handlelength=1,
            handletextpad=0.5,
            columnspacing=1.4,
        )

    a, b, c, d = axes.flat
    label(
        a, "A    整场飞行有多少次成功？", "各组独立运行至终局，柱高为成功率，数字为成功场次。"
    )
    arms = [
        ("full", "完整", TEAL),
        ("zero", "正值置零", BLUE),
        ("off", "屏蔽粗层写入", PALE),
        ("fine", "纯细层", SLATE),
    ]
    series = []
    for arm, name, col in arms:
        g = [flights[k, arm] for k in ("miss", "hit")]
        series.append((name, col, [(int(x["wins"]), int(x["n"])) for x in g]))
    columns(
        a,
        [
            f"{label}（{flights[k, 'full']['n']} 场）"
            for k, label in (("miss", "首步细层未触达"), ("hit", "首步细层已触达"))
        ],
        series,
        rates=True,
        counts=True,
    )
    t = effects["coarse", "zero"]
    label(
        b,
        "B    只有粗层触达时，正价值有帮助吗？",
        f"完整与正值置零对照，共 {t['n']} 次。四步进展限于 {t['safe4']} 对未提前越界的指令。",
    )
    columns(
        b,
        ["首步朝向速度", "四步进展", "折扣回报", "最终成功"],
        [
            ("完整更好", TEAL, [(int(t[k]), 1) for k in ("faster", "closer", "better", "win")]),
            (
                "完整更差",
                GOLD,
                [(int(t[k]), 1) for k in ("slower", "farther", "worse", "loss")],
            ),
        ],
    )
    label(
        c,
        "C    实际指令能否选中最高回报？",
        "遍历 17 个代表动作和各组连续指令，剔除所有动作同分的状态。",
    )
    series = []
    for arm, name, col in arms:
        if arm == "zero":
            continue
        g = [accuracy[k, arm] for k in ("coarse", "hit")]
        series.append((name, col, [(int(x["actual_hits"]), int(x["actual_n"])) for x in g]))
    columns(c, ["只有粗层触达", "细层延迟首次触达"], series, rates=True)
    label(
        d,
        "D    细层首次触达时，粗层仍会干预吗？",
        f"{n} 场相邻两步配对。屏蔽粗层新增写入后，对照完整策略的变化次数。",
    )
    columns(
        d,
        ["实际指令改变", "完整回报更高", "完整回报更低"],
        [
            (name, col, [(int(float(flip[m][k])), 1) for m in ("command", "better", "worse")])
            for k, name, col in (
                ("before", "首次触达前一步", BLUE),
                ("hit", "首次触达当步", TEAL),
            )
        ],
    )
    fig.text(
        0.05,
        0.036,
        "B、D 以决策次数计，回报相同不计胜负。C、D 的首次触达均排除起步即可触达的飞行。配对不确定性见报告。",
        fontsize=10.7,
        color=SLATE,
    )
    fig.savefig(
        root / "overview.png", dpi=160, facecolor="white", metadata={"Software": "R207"}
    )
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    draw(ap.parse_args().root)

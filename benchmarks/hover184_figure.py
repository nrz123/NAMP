"""Generate the R184 figure from verified summary tables."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.hover184 import ARMS, ROOT

INK = "#142e43"
NOTE = "#50677d"
TEAL = "#00786e"
INDIGO = "#405c9b"
AMBER = "#ad532b"
BG = "#edf1f4"


def figure(folder=ROOT):
    with (folder / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["mode"], r["arm"], r["panel"]): r for r in csv.DictReader(f)}
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "text.color": INK,
            "axes.unicode_minus": False,
            "xtick.color": NOTE,
            "ytick.color": INK,
            "font.size": 11,
        }
    )
    n = rows["long", "on_all", "all"]["n"]
    common = rows["long", "on_all", "six"]["n"]
    fig = plt.figure(figsize=(14, 7.6), facecolor="white")
    fig.text(
        0.045,
        0.911,
        "R184    区域赋值后，插值与动作拟合各有什么作用？",
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.045,
        0.854,
        f"MuJoCo 抗扰悬停    /    {n} 个配对起点    /    每步 4,000 次动力学调用上限    /    同一批 C 与 PUCT 快照",
        fontsize=12,
        color=NOTE,
    )
    y = [5.55, 4.55, 3.55, 2, 1, 0]
    labels = ["全点拟合", "仅根拟合", "不拟合"] * 2

    def column(left, width, title, unit, color, mode, panel, k, fmt):
        ax = fig.add_axes([left, 0.251, width, 0.436])
        values = [float(rows[mode, a, panel][k]) for a in ARMS]
        hi = max(max(values) * 1.12, 0.01)
        ax.set(xlim=(0, hi * 1.38), ylim=(-0.5, 6.05))
        ax.axis("off")
        fig.text(left, 0.765, title, weight="bold", fontsize=13)
        fig.text(left, 0.717, unit, color=NOTE, fontsize=10)
        ax.barh(y, [hi] * 6, height=0.47, color=BG)
        ax.barh(y, values, height=0.47, color=color)
        for pos, val in zip(y, values, strict=True):
            ax.text(
                hi * 1.35,
                pos,
                format(val, fmt),
                ha="right",
                va="center",
                fontsize=11,
                color=color,
                weight="bold",
            )

    def ypos(z):
        return 0.251 + 0.436 * (z + 0.5) / 6.55

    fig.text(0.045, 0.765, "运动规律", weight="bold", fontsize=13)
    fig.text(0.124, 0.765, "动作拟合", weight="bold", fontsize=13)
    fig.text(0.045, ypos(y[1]), "保留插值", weight="bold", va="center")
    fig.text(0.045, ypos(y[4]), "删除插值", weight="bold", va="center")
    for pos, label in zip(y, labels, strict=True):
        fig.text(0.124, ypos(pos), label, va="center")
    fig.add_artist(plt.Line2D([0.045, 0.95], [ypos(2.78)] * 2, color="#c7d4da", lw=0.8))
    column(0.216, 0.119, "1.5 秒成功", f"回合 / {n}", TEAL, "main", "all", "ok", ".0f")
    column(0.365, 0.119, "3 秒成功", f"回合 / {n}", TEAL, "long", "all", "ok", ".0f")
    column(0.516, 0.130, "首步 CPU", "秒，越低越好", INDIGO, "long", "six", "first_cpu", ".3f")
    column(0.674, 0.126, "名义深度", "步，最大展开层", NOTE, "long", "six", "raw", ".2f")
    column(0.826, 0.132, "有效时域", "步，严格重放", AMBER, "long", "six", "strict", ".3f")
    fig.text(
        0.045,
        0.163,
        f"成功数保留全部 {n} 个起点，要求连续 16 步按时执行且未越界。右侧三列取 3 秒期限下六组都交付首步的 {common} 个起点。",
        fontsize=11,
    )
    fig.text(
        0.045,
        0.104,
        "有效时域要求动作来源、后继格点和终止事件逐步匹配。前缀可为零，先跨迭代取均值，再按起点等权平均。各列条长只在列内可比。",
        fontsize=10.5,
        color=NOTE,
    )
    fig.savefig(folder / "hover.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure()

"""Far-distance frozen comparisons from R199 CSV tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root=Path(__file__).resolve().parents[1] / "portability199"):
    def rows(name):
        with (root / (name + ".csv")).open() as f:
            return [r for r in csv.DictReader(f) if r["distance"] == "3.6"]

    arms = ["center", "root_neg", "box_neg", "box", "empirical"]
    labels = [
        "格点中心",
        "仅保护当前根格",
        "仅调整失败判定¹",
        "区域完全覆盖",
        "下层状态分布",
    ]
    s = {r["arm"]: r for r in rows("summary")}
    h = {
        r["arm"]: r for r in rows("horizons") if r["iteration"] == "first" and r["level"] == "3"
    }
    y = np.arange(5)
    ink, muted, blue, teal, rust = "#132D40", "#486074", "#386495", "#087969", "#BF522F"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "ytick.color": ink,
            "xtick.color": muted,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(14, 6.1), facecolor="white")
    fig.text(
        0.035,
        0.91,
        "R199    放宽粗层吸收条件延长了预测，但远距离成功数没有增加",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.036,
        0.847,
        "3.6 m 定点飞行   /   相同的 64 个起点与风扰   /   共同冻结 R198 的 C 网络和 PUCT",
        color=muted,
        fontsize=12,
    )
    for i, (left, w, title, source, key, col, lim) in enumerate(
        [
            (0.205, 0.134, "安全根格误判", s, "first_3_fail", rust, 56),
            (0.398, 0.146, "带风有效步数", h, "wind", blue, 3.2),
            (0.595, 0.147, "粗层触达终点", s, "initial_moved", blue, 35),
            (0.801, 0.153, "实际成功 / 越界", s, "success", teal, 36),
        ]
    ):
        ax = fig.add_axes((left, 0.21, w, 0.51))
        ax.set_xlim(0, lim)
        ax.set_ylim(4.5, -0.5)
        ax.set_title(title, fontsize=13, loc="left", pad=16, weight="bold")
        ax.set_yticks(y, labels if i == 0 else [""] * 5)
        ax.set_xticks([])
        ax.tick_params(axis="y", pad=15)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.axvline(0, lw=1, color="#ADC0CF")
        for j in (0, 1) if i == 3 else (0,):
            color = rust if j else col
            vals = [float(source[a]["unsafe" if j else key]) for a in arms]
            yy = y + (0.16 if j else -0.16) if i == 3 else y
            ax.barh(yy, vals, height=0.235 if i == 3 else 0.36, color=color)
            for x, v in zip(yy, vals, strict=True):
                ax.text(
                    v + 0.04 * lim,
                    x,
                    f"{v:.2f}" if i == 1 else f"{int(v)}",
                    va="center",
                    color=color,
                    fontsize=11,
                    weight="bold",
                )
    fig.text(
        0.035,
        0.125,
        "前两列取首步首轮最粗层，1 步为 0.15 秒。第三列计首次决策任一粗层从非根命中终点的任务数。末列绿色为成功，橙色为越界。",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.035,
        0.071,
        "¹ 采用区域覆盖核验失败，正锚点沿用中心判定。单独保护根格为追加对照。区域覆盖和下层分布组的实际动作在本批冻结测试中相同。",
        fontsize=10,
        color=muted,
    )
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

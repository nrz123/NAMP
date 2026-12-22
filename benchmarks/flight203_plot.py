"""R203 paired outcomes and successful continuation under a fixed feedback law."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability203"


def plot(root):
    with (root / "summary.csv").open(encoding="utf-8") as file:
        rows = {(r["arm"], r["subset"]): r for r in csv.DictReader(file)}
    ink, slate, teal, blue, rust = "#152e44", "#4d6678", "#007872", "#4266ad", "#bc501e"
    tasks = ["near", "middle", "forward", "farther", "still", "cross", "reverse"]
    labels = [
        "顺向 1.2 m",
        "顺向 2.4 m",
        "顺向 3.6 m",
        "顺向 4.5 m",
        "静止 3.6 m",
        "横向 3.6 m",
        "反向 3.6 m",
    ]
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "text.color": ink,
            "axes.labelcolor": slate,
            "xtick.color": slate,
            "ytick.color": slate,
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.55))
    fig.subplots_adjust(left=0.128, right=0.965, bottom=0.228, top=0.74, wspace=0.24)
    fig.text(0.036, 0.906, "R203   飞行初速度与目标可达性", weight="bold", fontsize=19)
    fig.text(
        0.037,
        0.839,
        "每一档 64 次配对飞行，成功次数越高越好。目标半径 0.45 米，最多执行 16 步。",
        color=slate,
        fontsize=11,
    )
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=7)
        a.set_axisbelow(True)
    ax.set_title(
        "不同起点的闭环成功次数", loc="left", pad=10, color=ink, fontsize=13, weight="bold"
    )
    ax.grid(axis="x", color="#e1e8ed")
    ax.set_xticks(range(0, 65, 16))
    ax.set_xlim(0, 71)
    ax.set_yticks(np.arange(7), labels)
    ax.set_ylim(6.55, -0.55)
    for idx, (arm, color, label) in enumerate(
        (("post", teal, "完整多尺度"), ("fine", "#829ab0", "纯细层"))
    ):
        x = [int(rows[arm, t]["success"]) for t in tasks]
        y = np.arange(7) + (idx - 0.5) * 0.36
        ax.barh(y, x, 0.3, color=color, label=label)
        for k, n in enumerate(x):
            ax.text(n + 1.25, y[k], str(n), color=ink, va="center", fontsize=9.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False, ncol=2, fontsize=10)
    bx.set_title(
        "先由多尺度飞行，再换独立控制器",
        loc="left",
        pad=10,
        color=ink,
        fontsize=13,
        weight="bold",
    )
    bx.grid(axis="y", color="#e1e8ed")
    x = np.array([0, 2, 4, 6, 8, 12])
    bx.set_xlim(-0.35, 12.65)
    bx.set_ylim(-2, 69)
    bx.set_xticks(x)
    bx.set_yticks(range(0, 65, 16))
    for label, t, color, shape in zip(
        ("静止", "横向", "反向"), tasks[-3:], (teal, blue, rust), ("o", "s", "D"), strict=True
    ):
        y = [64] + [int(rows["post", t][f"rescue{i}"]) for i in x[1:]]
        bx.plot(x, y, color=color, marker=shape, lw=2.4, ms=6, label=label)
        for j in (2, 3):
            dx, dy = (-0.70, -4.8) if label == "横向" and j == 2 else (0.23, 2.2)
            bx.text(x[j] + dx, y[j] + dy, str(y[j]), color=color, fontsize=10, weight="bold")
    bx.legend(loc="upper right", frameon=False, fontsize=10)
    bx.set_xlabel("换控制器前已执行的步数", labelpad=8)
    fig.text(
        0.037,
        0.03,
        "右图保留原风序列、时限和已终止的结果。独立反馈只验证存在可行解，未参与 NAMP 训练或规划。",
        fontsize=10,
        color=slate,
    )
    fig.savefig(root / "reachability.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    plot(parser.parse_args().root)

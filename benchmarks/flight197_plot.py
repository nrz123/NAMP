"""Generate R197 publication notes from the validated tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(root=Path(__file__).resolve().parents[1] / "portability197"):
    def rows(name):
        with (root / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    stats = rows("summary")
    starts = rows("paired")
    hits = [r for r in rows("strict") if float(r["distance"]) == 3.6]
    viable = [r for r in hits if r["screened"] == "True"]
    kept = [r for r in viable if r["action_changed"] == "True"]
    wins = sum(r["post"] == "1" and r["action_only"] != "1" for r in kept)
    loss = sum(r["post"] != "1" and r["action_only"] == "1" for r in kept)
    ink, muted, teal, light, ochre = "#142E45", "#506779", "#00766C", "#DDE8EC", "#B25428"
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.spines.right": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    fig = plt.figure(figsize=(12.8, 5.75), facecolor="white")
    fig.text(
        0.045, 0.92, "R197    远距离终点能否通过粗层影响飞行决策？", size=19, weight="bold"
    )
    fig.text(
        0.046,
        0.855,
        "每档同一批 48 个起点，飞入半径 0.45 米的终点球即为成功。只有成功或越界才产生任务回报。",
        color=muted,
    )
    fig.text(0.046, 0.741, "实际到达次数", size=14, weight="bold")
    fig.text(0.59, 0.741, "远档粗层命中逐项复核", size=14, weight="bold")
    a = fig.add_axes([0.07, 0.221, 0.455, 0.423])
    a.set_axisbelow(True)
    a.grid(axis="y", color=light)
    for i, (tag, label, color) in enumerate(
        [
            ("fine", "纯细层", ink),
            ("post", "完整 NAMP", teal),
            ("neutral", "粗层正值置零", ochre),
            ("coast", "零控制", "#8B9FAB"),
        ]
    ):
        values = (
            [int(x["success"]) for x in stats if x["arm"] == tag]
            if tag != "coast"
            else [int(x["base"]) for x in starts if x["vs"] == "coast"]
        )
        bars = a.bar(
            np.arange(3) + 0.198 * (i - 1.5), values, width=0.17, label=label, color=color
        )
        a.bar_label(bars, padding=1, color=color, fontsize=10)
    a.set(
        xticks=range(3),
        xticklabels=["近   1.2 m", "中   2.4 m", "远   3.6 m"],
        yticks=[0, 12, 24, 36, 48],
        ylim=(0, 53),
    )
    a.tick_params(axis="x", pad=9)
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 0.982),
        frameon=False,
        ncol=4,
        fontsize=10,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.35,
    )
    b = fig.add_axes([0.59, 0.204, 0.36, 0.484])
    stages = [
        ("完整算法的细层无命中，粗层命中", len(hits)),
        ("同状态切回纯细层仍无命中", sum(r["same_fine_hit"] == "False" for r in hits)),
        ("再排除超时与违反位移上界的命中", len(viable)),
        ("其中，正值回传改变了控制指令", len(kept)),
    ]
    for i, (name, count) in enumerate(stages):
        y = 3 - i
        b.text(0, y + 0.23, name, color=ink, size=11)
        b.text(14.5, y + 0.23, f"{count} 次", ha="right", weight="bold", color=teal)
        b.barh(y, 14.5, color="#E3EEEF", height=0.18)
        b.barh(y, count / len(hits) * 14.5, color=teal if i == 3 else "#5E9898", height=0.18)
    b.set(xlim=(0, 14.5), ylim=(-0.24, 3.8))
    b.axis("off")
    fig.text(0.046, 0.069, "左图按航程计数，右图按决策计数。", color=muted, fontsize=10)
    fig.text(
        0.59,
        0.069,
        f"保留价值表并换用对照指令后，新增 {loss} 次成功，损失 {wins} 次成功。",
        color=ochre,
        fontsize=10,
    )
    fig.savefig(root / "comparison.png", dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    main()

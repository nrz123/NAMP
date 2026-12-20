"""用已核验的 CSV 绘制 R162 结果图。只画图时才需要 Matplotlib。"""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "portability162"
PHASES = ["initial", "r4", "r8", "r16", "r32"]
ROUNDS = [0, 4, 8, 16, 32]
TASKS = dict(
    buffer="Inventory",
    cascade="Cascade",
    servo="Servo",
    pendulum="Pendulum",
    thermal="Thermal",
    drift="Drift",
    all="Pooled",
)
INK, BLUE, ORANGE = "#182F46", "#007C80", "#B65123"


def read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def draw(folder):
    mpl.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9AABB7",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.095, wspace=0.32, hspace=0.6)
    series = [
        [r for r in read(folder, "summary") if r["split"] == "valid"],
        [r for r in read(folder, "directions") if r["subset"] == "all"],
    ]
    lines = []
    for ax, rows, metric, title in zip(
        axes[0],
        series,
        ["discounted", "loss"],
        ["a   Validation return (higher is better)", "b   Direction loss (lower is better)"],
        strict=True,
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color="#E0E7EC")
        for group, color, marker, label in [
            ("a", BLUE, "s", "Stream A"),
            ("b", ORANGE, "^", "Stream B"),
            ("all", INK, "o", "Pooled"),
        ]:
            data = {
                r["phase"]: float(r[metric])
                for r in rows
                if r["task"] == "all" and r["stream"] == group
            }
            (line,) = ax.plot(
                ROUNDS,
                [data[k] for k in PHASES],
                color=color,
                marker=marker,
                lw=2 if group == "all" else 1.25,
                ms=5,
                label=label,
            )
            if metric == "loss":
                lines.append(line)
        ax.set_xticks(ROUNDS)
        ax.set_xlabel("Additional episodes per stream and task")
        ax.margins(y=0.15)
    fig.legend(handles=lines, ncol=3, loc="upper center", frameon=False)
    paired = read(folder, "paired")
    for ax, metric, title, scale in zip(
        axes[1],
        ["return_delta", "success_delta"],
        ["c   Test return change", "d   Test safety rate change (pp)"],
        [1, 100],
        strict=True,
    ):
        rows = {r["task"]: r for r in paired if r["metric"] == metric and r["old"] == "initial"}
        ax.set_title(title, loc="left")
        ax.axvline(0, c="#8B9BA7", ls="--", lw=1)
        ax.axhspan(5.5, 6.5, color="#E8F0F6", zorder=-1)
        for i, k in enumerate(TASKS):
            lo, x, hi = [float(rows[k][f]) * scale for f in ("lo", "delta", "hi")]
            ax.errorbar(
                x,
                i,
                xerr=[[x - lo], [hi - x]],
                fmt="D" if k == "all" else "o",
                color=INK if k == "all" else BLUE,
                ms=5,
                lw=1.6,
                capsize=3,
            )
        ax.set_yticks(range(len(TASKS)), list(TASKS.values()))
        ax.set_ylim(6.52, -0.5)
        bound = max(abs(np.asarray(ax.get_xlim())))
        ax.set_xlim(-bound, bound)
        ax.set_xlabel("Episode 32 minus initial policy (95% paired interval)")
    fig.savefig(folder / "learning.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    draw(parser.parse_args().folder)

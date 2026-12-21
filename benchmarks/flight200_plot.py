"""Replot two illustrative trajectories. Requires Matplotlib and Noto Sans CJK."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.flight197 import Flight
from experiments.flight200 import ROOT
from experiments.hover180 import read


def trajectory(seed, seq):
    e = Flight(seed, 3.6)
    d = [np.linalg.norm(e.goal - e.s[:3])]
    for a in seq:
        assert not e.event(e.s)
        e.step(a)
        d.append(np.linalg.norm(e.goal - e.s[:3]))
    assert e.event(e.s) or e.steps == e.limit
    return d


def plot(root):
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "font.size": 11, "axes.unicode_minus": False}
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.35))
    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.2, top=0.75, wspace=0.16)
    navy, blue, orange = "#142f46", "#056f71", "#ac4e18"
    for ax, seed in zip(axes, (200226, 200251), strict=True):
        episode = read(root / f"{seed}.json.gz")[2]
        main = episode["post"]["log"]
        alt = episode["post_pairs"][0]["off"]
        assert main[0]["extra"]
        d = trajectory(seed, [r["action"] for r in main])
        v = trajectory(seed, [alt["action"]] + [u[0] for u in alt["branch"]["log"]])
        ax.axhspan(0, Flight.radius, color="#e1f3eb")
        ax.axhline(Flight.radius, ls=":", color="#73998a", lw=1)
        ax.plot(d, color=blue, lw=2.3, marker="o", ms=3.7, label="完整 NAMP")
        ax.plot(
            v,
            color=orange,
            lw=2.1,
            marker="o",
            ms=3.4,
            ls="--",
            label="仅替换第一步，随后恢复完整规划",
        )
        ax.set_xlim(-0.15, 16.3)
        ax.set_ylim(0, 3.86)
        ax.set_xticks(range(0, 17, 2))
        ax.set_yticks((0, 1, 2, 3))
        ax.set_xlabel("已执行控制步", color=navy)
        ax.grid(axis="y", color="#dee5ea", lw=0.8)
        ax.tick_params(length=0, pad=5, colors="#42596e")
        ax.spines[:].set_visible(False)
        ax.text(0.35, 0.15, "目标区", fontsize=9, color="#265e48")
        title = "完整动作第 9 步到达" if seed == 200226 else "替换首步后到达"
        ax.set_title(f"{seed}   {title}", loc="left", pad=9, fontsize=12, color=navy)
        assert (d[-1] <= Flight.radius) == (seed == 200226)
        assert (v[-1] <= Flight.radius) == (seed == 200251)
    axes[0].set_ylabel("距目标中心（米）", color=navy)
    fig.text(
        0.04,
        0.91,
        "两条粗层路径都未能回放到终点，首步对成败的影响相反",
        fontsize=16,
        color=navy,
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.003),
        ncol=2,
        frameon=False,
    )
    fig.savefig(root / "examples.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    plot(ap.parse_args().root)

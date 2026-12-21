"""Generate the comparison from verified CSVs only."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "portability173"


def read(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    hits = {(r["group"], r["arm"]): r for r in read("history") if r["completed"] == "all"}
    effects = {
        r["contrast"][0]: r
        for r in read("paired")
        if r["metric"] == "success" and r["contrast"][-1] == "A"
    }
    ok = {r["arm"]: round(float(r["success"]) * int(r["n"])) for r in read("episodes_summary")}
    ink = "#172e48"
    colors = [ink, "#a24b23", "#00736a", "#6244a0", "#9c436c"]
    plt.rcParams.update(
        {
            "text.color": ink,
            "font.size": 11,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1, 1.05]}
    )
    fig.subplots_adjust(left=0.065, bottom=0.245, top=0.75, right=0.96, wspace=0.50)
    fig.text(
        0.04,
        0.90,
        "NAMP   /   R173     Conditional review on held-out demand shocks",
        fontsize=17,
        weight="bold",
    )
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7)
    ax.set_title(
        "Optimal commands on baseline states", loc="left", pad=17, weight="bold", fontsize=13
    )
    ax.grid(axis="y", color="#dde6ed")
    for i, a in enumerate("ABC"):
        for j, g in enumerate(["R172", "R173"]):
            r = hits[g, a]
            h, n = int(r["hit"]), int(r["n"])
            x = j + 0.235 * (i - 1)
            ax.bar(x, 100 * h / n, width=0.208, color=colors[i], alpha=0.68 if j == 0 else 1)
            ax.text(x, 100 * h / n + 1, f"{a} {h}", ha="center", fontsize=10, weight="bold")
    ax.set(
        ylim=(0, 55), yticks=range(0, 51, 10), yticklabels=[f"{t}%" for t in range(0, 51, 10)]
    )
    ax.set_xticks(
        [0, 1],
        [
            f"{g}   /   {hits[g, 'A']['n']} decisions\n{note}"
            for g, note in zip(("R172", "R173"), ("post hoc", "held out"))
        ],
    )
    bx.set_title(
        "Success difference vs A (percentage points)",
        loc="left",
        pad=17,
        weight="bold",
        fontsize=12,
    )
    bx.axvline(0, color="#899caf", ls="--", lw=1.3)
    bx.grid(axis="x", color="#e5edf1")
    labels = []
    for i, (a, name) in enumerate(
        zip("BCDE", ["Fixed", "Conditional", "Rollback", "Weighted"])
    ):
        labels.append(f"{a}  {name}   {ok[a]}/64")
        x, lo, hi = [float(effects[a][k]) * 100 for k in ("d", "lo", "hi")]
        bx.errorbar(
            [x],
            [3 - i],
            xerr=[[x - lo], [hi - x]],
            fmt="o",
            ms=8,
            capsize=5,
            lw=2.3,
            color=colors[i + 1],
        )
        bx.text(x, 3 - i + 0.18, f"{x:+.2f}", ha="center", color=colors[i + 1], weight="bold")
    bx.set_yticks(range(3, -1, -1), labels)
    bx.set_ylim(-0.45, 3.55)
    bx.set_xlabel(f"R173    /    A baseline   {ok['A']}/64", labelpad=9)
    fig.text(
        0.045,
        0.048,
        "Left   Counts of exact optimal hits at steps 7–10.     Right   Paired 95% bootstrap intervals over 32 seeds, keeping both streams together.",
        fontsize=10,
        color="#425872",
    )
    fig.savefig(ROOT / "audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

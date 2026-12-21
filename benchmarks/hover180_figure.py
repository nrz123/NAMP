"""Generate the figure from the verified R180 tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "portability180"


def table(name):
    with (folder / f"{name}.csv").open() as fh:
        return list(csv.DictReader(fh))


def plot():
    stats = {r["metric"]: r for r in table("paired")}
    rows = [r for r in table("sensitivity") if int(r["cap"]) <= 5000]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#ccd6db",
            "text.color": "#142d42",
            "xtick.color": "#365165",
            "ytick.color": "#365165",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(13.2, 4.55), gridspec_kw={"width_ratios": [0.86, 1.05, 1.26]}
    )
    fig.subplots_adjust(left=0.05, right=0.97, top=0.75, bottom=0.22, wspace=0.31)
    fig.text(0.035, 0.91, "R180    |    Six-degree-of-freedom hover", size=18, weight="bold")
    fig.text(
        0.035,
        0.845,
        "32 paired starts   /   12 state variables   /   4 controls   /   16 control intervals",
        size=11,
        color="#466478",
    )
    for ax, title in zip(
        axes,
        ["A   First-decision work", "B   First-decision depth", "C   Success by call limit"],
        strict=True,
    ):
        ax.set_title(title, loc="left", size=12, weight="bold", pad=10)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e0e6ea")
        ax.set_axisbelow(True)
    for i, (name, lab, color) in enumerate(
        [("fine", "Fine only", "#456b9c"), ("full", "Multiscale", "#bc4b27")]
    ):
        a, b, c = axes
        n = float(stats["nodes"][name])
        a.bar(i, n, color=color, width=0.54)
        a.text(i, n + 55, f"{n:,.0f}", ha="center", weight="bold", color=color)
        for j, k in enumerate(["raw", "strict", "executed"]):
            v = float(stats[k][name])
            x = j + (i - 0.5) * 0.37
            b.bar(x, v, width=0.34, color=color)
            b.text(
                x,
                v + 0.12,
                f"{v:.2f}" if v >= 1 else f"{v:.3f}" if v else "0",
                ha="center",
                color=color,
                size=9,
            )
        c.plot(
            [int(r["cap"]) for r in rows],
            [int(r[name]) for r in rows],
            marker="o",
            ms=4,
            lw=2.3,
            color=color,
            label=lab,
        )
    a.set_xticks([0, 1], ["Fine only", "Multiscale"])
    a.set_xlabel("Node expansions", labelpad=9)
    a.set_ylim(0, 2180)
    b.set_xticks(range(3), ["Raw", "Strict", "Executed"])
    b.set_xlabel("Mean steps per iteration", labelpad=9)
    b.set_ylim(0, 4.9)
    c.set_ylim(-0.3, 12)
    c.set_xticks([2000, 3000, 4000, 5000])
    c.set_xlabel("Calls per decision", labelpad=9)
    c.set_ylabel("Successful runs out of 32")
    c.axvline(4000, color="#707e85", ls="--", lw=1)
    c.legend(frameon=False, loc="upper left")
    fig.text(
        0.035,
        0.035,
        "The primary limit was 4,000. Panel C uses frozen stream A and retrospective limits. CEM succeeded in all 32 runs at 4,000.",
        size=10,
        color="#466478",
    )
    fig.savefig(folder / "hover.png", dpi=155)


if __name__ == "__main__":
    plot()

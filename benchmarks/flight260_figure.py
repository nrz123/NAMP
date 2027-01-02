"""Generate the paired R256 versus D24 forest plot from the archived effect table."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot(source, dest):
    with (source / "effects.csv").open(newline="") as fp:
        data = {
            (r["scope"], r["metric"]): r for r in csv.DictReader(fp) if r["reference"] == "D24"
        }
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#b9c9cf",
            "xtick.color": "#466271",
            "ytick.color": "#264154",
            "text.color": "#17374a",
            "svg.hashsalt": "flight260",
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(14, 6.4))
    fig.text(0.045, 0.908, "Frozen NAMP vs. cross-entropy search", weight="bold", size=21)
    fig.text(
        0.045,
        0.849,
        "R256 compared with D24     /     2,880 new matched tasks     /     720 independent seed clusters",
        size=12,
        color="#496477",
    )
    labels = ["Cohort A", "Cohort B", "Cohort C", "New pooled", "Historical"]
    scopes = ["A", "B", "C", "new", "history"]
    metrics = [
        ("success", "Success rate", "pp"),
        ("post", "Collision rate", "pp"),
        ("n_calls", "Dynamics calls", "%"),
        ("seconds", "CPU time", "%"),
    ]
    for j, (key, label, unit) in enumerate(metrics):
        x = 0.141 + 0.215 * j
        ax = fig.add_axes((x, 0.274, 0.18, 0.42))
        values = np.array(
            [[float(data[s, key][k]) for k in ("lo", "delta", "hi")] for s in scopes]
        )
        lo = min(0, values.min(), -1 if j == 0 else 0)
        hi = max(0, values.max())
        if j >= 2:
            lo, hi = values.min(), values.max()
        d = max(0.1, hi - lo)
        ax.set_xlim(lo - 0.09 * d, hi + 0.09 * d)
        ax.set_ylim(4.6, -0.65)
        ax.set_yticks(range(5), labels if j == 0 else [""] * 5)
        ax.tick_params(axis="y", length=0, pad=14)
        ax.tick_params(axis="x", labelsize=9.4)
        ax.axhspan(2.56, 3.44, color="#e2f3ef", zorder=0)
        if lo <= 0 <= hi:
            ax.axvline(0, color="#7b929c", lw=0.9, zorder=1)
        if j == 0:
            ax.axvline(-1, color="#b86d29", lw=1.3, ls="--", zorder=1)
        for i, (lower, m, upper) in enumerate(values):
            color = "#698195" if i == 4 else "#007466" if i == 3 else "#214961"
            ax.plot(
                [lower, upper],
                [i, i],
                lw=3 if i == 3 else 2,
                color=color,
                solid_capstyle="round",
            )
            ax.scatter(
                m,
                i,
                marker="D" if i == 3 else "o",
                s=58 if i == 3 else 34,
                color=color,
                zorder=4,
            )
        fig.text(x, 0.756, f"{label} ({unit})", size=11.6, weight="bold")
        fig.text(
            x, 0.163, f"{values[3, 1]:+.2f} {unit}", color="#007466", size=15.5, weight="bold"
        )
        fig.text(
            x,
            0.117,
            f"95% CI   [{values[3, 0]:+.2f}, {values[3, 2]:+.2f}]",
            color="#4d6677",
            size=10.1,
        )
    fig.text(
        0.045,
        0.038,
        "R256 minus D24. Higher success and lower collisions / costs favor NAMP. Dashed line: −1 pp margin. Historical data excluded from the new estimate.",
        color="#466271",
        size=10,
    )
    fig.savefig(dest, dpi=130, metadata={"Date": None} if dest.suffix == ".svg" else {})
    plt.close(fig)
    if dest.suffix == ".svg":
        dest.write_text(
            "\n".join(line.rstrip() for line in dest.read_text().splitlines()) + "\n"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    plot(a.source, a.dest)

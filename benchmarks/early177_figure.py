"""Common decision points and independent simulations under the same cap."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1] / "portability177"


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(folder=ROOT):
    effects = {r["arm"]: r for r in read(folder, "leads") if r["group"] == "online_rule"}
    episodes = {r["arm"]: r for r in read(folder, "episodes_summary")}
    offline = {r["arm"]: r for r in read(folder, "offline_summary")}
    n = int(effects["0"]["n"])
    count = offline["0"]["n"]
    teal, ink, muted, light, ochre = "#087971", "#193755", "#607990", "#d2e4ec", "#c67826"
    plt.rcParams.update(
        {
            "text.color": ink,
            "font.size": 11,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(left=0.133, bottom=0.245, top=0.78, right=0.94, wspace=0.31)
    fig.text(
        0.028,
        0.91,
        "NAMP   /   R177     When should a later action be reconsidered?",
        fontsize=17,
        weight="bold",
    )
    common = "S43210BA"
    a.set_title(
        f"Repair timing   /   {n} recoverable paths",
        loc="left",
        weight="bold",
        pad=16,
        fontsize=12,
    )
    b.set_title(
        "Decision accuracy and task success", loc="left", weight="bold", pad=16, fontsize=12
    )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.set_ylim(-0.5, 7.5)
        ax.grid(axis="x", color="#e2e8ec")
    a.set_yticks(
        range(8),
        [
            "Signals",
            "4 earlier",
            "3 earlier",
            "2 earlier",
            "1 earlier",
            "No shift",
            "Sequential",
            "Original",
        ],
    )
    a.set_xlim(0, n * 1.22)
    b.set_yticks([])
    b.set_xlim(0, 55)
    b.set_xticks(range(0, 51, 10), [f"{i}%" for i in range(0, 51, 10)])
    for i, k in enumerate(common):
        if k not in effects:
            a.text(1, i, "No repair", va="center", color=muted)
        else:
            e = effects[k]
            timely = int(e["timely"])
            safe = int(e["recovered"])
            assert 0 <= safe <= timely <= n
            a.barh(i, timely, color=light, height=0.54)
            a.barh(i, safe, color=teal, height=0.54)
            a.text(
                timely + 0.02 * n,
                i,
                f"{safe} / {timely}",
                va="center",
                weight="bold",
                fontsize=10,
            )
        for r, v, y, col, mark in [
            (offline[k], "hit", i + 0.16, ink, "o"),
            (episodes[k], "success", i - 0.16, ochre, "s"),
        ]:
            x = 100 * float(r[v])
            b.plot([0, x], [y, y], lw=1.6, color=col, alpha=0.42)
            b.scatter(x, y, s=32, color=col, marker=mark)
            b.text(x + 1.6, y, f"{x:.1f}%", va="center", fontsize=9.5, color=col)
    opts = dict(
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.103),
        frameon=False,
        ncol=2,
        fontsize=10,
        columnspacing=1.6,
    )
    a.legend(
        handles=[
            Patch(color=teal, label="Recovered"),
            Patch(color=light, label="Timely attempts"),
        ],
        **opts,
    )
    b.legend(
        handles=[
            Line2D([], [], color=ink, marker="o", label=f"Optimal  (n = {count})"),
            Line2D(
                [], [], color=ochre, marker="s", label=f"Success  (n = {episodes['0']['n']})"
            ),
        ],
        **opts,
    )
    fig.text(
        0.03,
        0.063,
        "Shifts are relative to the first negative score and stop at the second action. Timely means at or before the first irreversible action.",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.03,
        0.026,
        "Repair and accuracy use matched states. Success uses 24-step simulations on two frozen streams with paired disturbances.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(folder / "audit.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

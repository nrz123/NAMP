"""Seed-paired inference. Separate complete flights, first attempts and common starts."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from benchmarks.hover181 import holm
from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover184_verify import DEPTH
from experiments.hover184 import ARMS, CASES, LIMITS

BASE = ARMS[0]
COSTS = ("first_cpu", "first_calls", "nodes", "coarse", "edges", "first_wall")
PRIMARY = ("ok", "strict", "first_cpu")
HORIZONS = (*DEPTH, "realized", "same")


def describe(rows, mode, arm, panel):
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "ok",
            "exit",
            "cut",
            "timeout",
            "steps",
            "attempts",
            "priors",
            "restored",
            "iterations",
            "delivered",
            "novel",
            "fits",
            "interpolations",
            "added",
        )
    }
    done = totals["steps"]
    return dict(
        mode=mode,
        arm=arm,
        panel=panel,
        n=len(rows),
        a=sum(r["ok"] for r in rows if r["stream"] == "a"),
        b=sum(r["ok"] for r in rows if r["stream"] == "b"),
        **totals,
        **{
            "per_attempt_" + k: sum(r[k] for r in rows) / totals["attempts"]
            for k in ("cpu", "wall", "calls")
        },
        peak=max(r["peak"] for r in rows),
        **{k: mean(r[k] for r in rows) for k in (*COSTS, *HORIZONS)},
        fit_per_step=totals["fits"] / done if done else None,
        any_strict=sum(r["strict"] > 0 for r in rows),
        any_executed=sum(r["executed"] > 0 for r in rows),
        any_realized=sum(r["realized"] > 0 for r in rows),
    )


def contrast(out, mode, a, b, metric, index, seeds, panel):
    def series(arm):
        return [index[mode, c, arm][metric] for c in seeds]

    x, y = series(a), series(b)
    d = [v - u for u, v in zip(x, y, strict=True)]
    out["paired"].append(
        dict(
            mode=mode,
            reference=a,
            arm=b,
            panel=panel,
            metric=metric,
            n=len(seeds),
            ref_mean=mean(x),
            arm_mean=mean(y),
            **interval(seeds, d),
            positive=sum(v > 0 for v in d),
            negative=sum(v < 0 for v in d),
            p=signed_p(d),
            holm=None,
        )
    )


def scales(out):
    # Descriptive breakdown of the first decision. Count iterations but
    # average horizons within seed first; no independence assumption on layers.
    strata = defaultdict(list)
    for r in out.pop("_scales", []):
        strata[r["arm"], r["level"]].append(r)
    for (arm, level), rows in sorted(strata.items()):
        reasons = Counter(r["first_support"] for r in rows)
        groups = defaultdict(list)
        for r in rows:
            groups[r["case"]].append(r)
        out["scales"].append(
            dict(
                arm=arm,
                level=level,
                n=len(groups),
                iterations=len(rows),
                **{
                    k: mean(mean(v[k] for v in group) for group in groups.values())
                    for k in (*DEPTH, "same", "points", "expanded", "merged", "extra")
                },
                **{
                    key: reasons[key]
                    for key in (
                        "supported",
                        "anchor",
                        "other_source",
                        "inferred",
                        "absent",
                        "event",
                        "same_cell",
                    )
                },
            )
        )


def summarize(out, cases=CASES):
    scales(out)
    index = {(r["mode"], r["case"], r["arm"]): r for r in out["episodes"]}
    assert len(index) == len(cases) * len(ARMS) * len(LIMITS)
    for mode in LIMITS:
        common = [c for c in cases if all(index[mode, c, arm]["delivered"] for arm in ARMS)]
        for arm in ARMS:
            for panel, seeds in (("all", cases), ("six", common)):
                if not seeds:
                    continue
                rows = [index[mode, c, arm] for c in seeds]
                out["summary"].append(describe(rows, mode, arm, panel))
        for a, b in combinations(ARMS, 2):
            both = [
                c
                for c in cases
                if index[mode, c, a]["delivered"] and index[mode, c, b]["delivered"]
            ]
            for metric in (
                "ok",
                "timeout",
                "cut",
                "exit",
                "delivered",
                "strict",
                "executed",
                "realized",
                "steps",
            ):
                contrast(out, mode, a, b, metric, index, cases, "all")
            for panel, seeds in (("six", common), ("both", both)):
                if not seeds:
                    continue
                for metric in (
                    "first_cpu",
                    "first_calls",
                    "nodes",
                    "raw",
                    "strict",
                    "executed",
                ):
                    contrast(out, mode, a, b, metric, index, seeds, panel)
    for k in PRIMARY:
        selected = [
            r
            for r in out["paired"]
            if r["reference"] == BASE
            and r["metric"] == k
            and r["panel"] == ("six" if k == "first_cpu" else "all")
        ]
        for row, p in zip(selected, holm([r["p"] for r in selected]), strict=True):
            row["holm"] = p

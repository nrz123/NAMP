"""Case-paired inference and fixed-path drift summaries for R196."""

from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from benchmarks.hover181 import holm
from benchmarks.hover182_stats import interval
from experiments.hover196 import ARMS, CASES, HISTORY, NEW

PANELS = {"history": HISTORY, "new": NEW, "all": CASES}
CONTRASTS = [(a, "base") for a in ARMS if a != "base"] + [
    ("on12", "off12"),
    ("on8", "off8"),
    ("on6", "off6"),
    ("long6", "on6"),
]
METRICS = (
    "ok",
    "hit",
    "loss",
    "concordance",
    "discounted",
    "step_calls",
    "step_ms",
    "first_calls",
    "first_ms",
    "raw",
    "fine",
    "strict",
    "mode",
    "reference",
    "windy",
    "aligned",
    "gain",
    "beyond_mode",
)
PRIMARY = (("on8", "base", "hit"), ("on8", "base", "ok"), ("on8", "off8", "mode"))


def signed_p(d):
    # Count with Python integers even when differences are NumPy scalars.
    n = sum(1 for v in d if v != 0)
    wins = sum(1 for v in d if v > 0)
    return float(binomtest(wins, n, 0.5).pvalue) if n else 1.0


def totals(panel, arm, rows, times, peak):
    def total(k):
        return sum(r[k] for r in rows)

    durations = np.asarray([v for r in rows for v in times[r["case"], arm]])
    attempts = total("n")
    assert len(durations) == attempts
    return dict(
        panel=panel,
        arm=arm,
        cases=len(rows),
        decisions=attempts,
        **{
            k: total(k)
            for k in (
                "ok",
                "hit",
                "top3",
                "timeout",
                "rounds",
                "changed",
                "inserted",
                "prior",
                "calls",
                "cpu_ms",
                "nodes",
                "over",
                "in_time",
                "longer",
            )
        },
        **{
            k: mean(r[k] for r in rows)
            for k in (
                "first_ms",
                "first_calls",
                "concordance",
                "loss",
                "raw",
                "fine",
                "coarse",
                "strict",
                "mode",
                "aligned",
                "reference",
                "windy",
                "gain",
                "ref_length",
            )
        },
        **{
            k: round(total(k) * 4)
            for k in (
                "trials",
                "gain_rounds",
                "mixed",
                "reached",
                "beyond_raw",
                "beyond_strict",
                "beyond_mode",
                "beyond_reference",
                "beyond_windy",
            )
        },
        matched_mass=total("mass") / total("trials") if total("trials") else None,
        discounted=None if total("timeout") else total("discounted") / len(rows),
        longest=max(r["max_depth"] for r in rows),
        step_ms=total("cpu_ms") / attempts,
        step_calls=total("calls") / attempts,
        step_nodes=total("nodes") / attempts,
        step_added=total("inserted") / attempts,
        peak_calls=max(peak[r["case"], arm] for r in rows),
        peak_ms=float(max(durations)),
        p95=float(np.quantile(durations, 0.95)),
        within150=float(np.mean(durations <= 150)),
    )


def drift(panel, arm, errors, out):
    paths = defaultdict(list)
    for r in errors:
        key = r["case"], r["iteration"], r["scale"]
        paths[key].append(r)
        assert r["k"] == len(paths[key])
    for h in (0, 2, 3, 4):
        # h=0 reports the available paths at each distance. Positive h
        # forces identical trajectories on both sides of a comparison.
        for k in range(1, (h or max(map(len, paths.values()), default=0)) + 1):
            pairs = [(p[0], p[k - 1]) for p in paths.values() if len(p) >= max(k, h)]
            if not pairs:
                continue
            by_case = defaultdict(list)
            for x, y in pairs:
                by_case[x["case"]].append(y["scaled"] - x["scaled"])
            diffs = [mean(v) for v in by_case.values()]
            out["drift"].append(
                dict(
                    panel=panel,
                    arm=arm,
                    fixed=h,
                    k=k,
                    paths=len(pairs),
                    cases=len(by_case),
                    **{
                        m: mean(y[m] for _, y in pairs)
                        for m in (
                            "position",
                            "scaled",
                            "local",
                            "grid",
                            "match",
                            "supported",
                            "consecutive",
                            "inferred",
                            "mass",
                        )
                    },
                    **interval(list(by_case), diffs),
                    p=signed_p(diffs),
                )
            )


def summarize(out):
    idx = {(r["case"], r["arm"]): r for r in out["episodes"]}
    for panel, cases in PANELS.items():
        subset = set(cases)
        for a in ARMS:
            rows = [idx[c, a] for c in cases]
            r = totals(panel, a, rows, out["_times"], out["_peak"])
            if a == "base":
                ref = r
            r["save_calls"] = 1 - r["step_calls"] / ref["step_calls"]
            r["save_cpu"] = 1 - r["step_ms"] / ref["step_ms"]
            r["save_total_calls"] = 1 - r["calls"] / ref["calls"]
            r["save_total_cpu"] = 1 - r["cpu_ms"] / ref["cpu_ms"]
            out["summary"].append(r)
            if ARMS[a][2]:
                drift(
                    panel,
                    a,
                    [v for v in out["errors"] if v["case"] in subset and v["arm"] == a],
                    out,
                )
        adjust = []
        for a, b in CONTRASTS:
            for k in METRICS:
                if any(idx[c, t][k] is None for c in cases for t in (a, b)):
                    continue
                d = [float(idx[c, a][k] - idx[c, b][k]) for c in cases]
                row = dict(
                    panel=panel,
                    left=a,
                    right=b,
                    metric=k,
                    n=len(d),
                    **interval(cases, d),
                    positive=sum(v > 0 for v in d),
                    negative=sum(v < 0 for v in d),
                    tied=sum(v == 0 for v in d),
                    p=signed_p(d),
                    holm=None,
                )
                if panel == "new" and (a, b, k) in PRIMARY:
                    adjust.append(row)
                out["paired"].append(row)
        for r, v in zip(adjust, holm([r["p"] for r in adjust]), strict=True):
            r["holm"] = v

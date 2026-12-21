"""只在同一种子内形成差，保留共同起点与分叉后闭环的区别。"""

from math import comb
from statistics import mean

import numpy as np

from benchmarks.hover181 import holm
from benchmarks.hover182_verify import HORIZONS
from experiments.hover181 import stream
from experiments.hover182 import CASES, CORE, GRIDS, LIMITS

PRIMARY = ("nodes", "strict", "ok")
METRICS = (
    *PRIMARY,
    "edges",
    "fine_nodes",
    "coarse_nodes",
    "first_calls",
    "first_cpu",
    "delivered",
    "raw",
    "direct",
    "executed",
    "near",
    "loose",
    "steps",
    "timeout",
    "cut",
    "exit",
)


def signed_p(d):
    """双侧精确符号检验。与尺度对应的零差不参加二项检验。"""
    positive = sum(x > 0 for x in d)
    negative = sum(x < 0 for x in d)
    n = positive + negative
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)


def interval(seeds, delta):
    assert len(seeds) == len(delta) and len(seeds)
    rng = np.random.default_rng(182)
    totals = np.zeros(10000)
    for group in ("a", "b"):
        x = np.array(
            [v for c, v in zip(seeds, delta, strict=True) if stream(c) == group], dtype=float
        )
        if len(x):
            totals += x[rng.integers(len(x), size=(len(totals), len(x)))].sum(axis=1)
    lo, hi = np.quantile(totals / len(seeds), [0.025, 0.975])
    return dict(delta=mean(delta), lo=lo, hi=hi)


def summarize(rows, mode, arm, panel):
    n = len(rows)
    attempts = sum(r["attempts"] for r in rows)

    def average(k):
        return mean(r[k] for r in rows) if rows[0][k] is not None else None

    def cost(k):
        return sum(r[k] for r in rows) / attempts if rows[0][k] is not None else None

    return dict(
        mode=mode,
        arm=arm,
        panel=panel,
        n=n,
        a=sum(r["ok"] for r in rows if r["stream"] == "a"),
        b=sum(r["ok"] for r in rows if r["stream"] == "b"),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "ok",
                "exit",
                "cut",
                "timeout",
                "delivered",
                "attempts",
                "priors",
                "restored",
            )
        },
        **{
            k: average(k)
            for k in (
                "nodes",
                "edges",
                "fine_nodes",
                "coarse_nodes",
                "first_calls",
                "first_cpu",
                "steps",
                *HORIZONS,
            )
        },
        **{k: cost(k) for k in ("calls", "cpu", "wall", "total_nodes", "total_edges")},
        peak=max(r["peak"] for r in rows),
        max_cpu=max(r["max_cpu"] for r in rows),
    )


def paired(out, index, mode, grid, seeds, panel):
    def group(r):
        return index[mode, r, grid + "_full"], index[mode, r, grid + "_fine"]

    for subset in ("all", "both"):
        cases = [c for c in seeds if subset == "all" or all(r["delivered"] for r in group(c))]
        if not cases:
            continue
        for k in METRICS:
            if subset == "both" and k not in (
                "nodes",
                "edges",
                "first_calls",
                "first_cpu",
                *HORIZONS,
            ):
                continue
            full, fine = zip(*[(u[k], v[k]) for u, v in map(group, cases)])
            d = [x - y for x, y in zip(full, fine, strict=True)]
            out["paired"].append(
                dict(
                    mode=mode,
                    grid=grid,
                    panel=panel,
                    subset=subset,
                    metric=k,
                    n=len(d),
                    full=mean(full),
                    fine=mean(fine),
                    positive=sum(x > 0 for x in d),
                    negative=sum(x < 0 for x in d),
                    tie=d.count(0),
                    **interval(cases, d),
                    p=signed_p(d),
                    holm=None,
                )
            )


def factorial(out, index, mode):
    """交互项为不同格长下多尺度效应之差，限定共同的 32 个种子。"""
    for grid in ("wide", "auto"):
        for metric in (
            "ok",
            "nodes",
            "strict",
            "executed",
            "first_cpu",
            "first_calls",
            "timeout",
            "cut",
        ):

            def effect(scale, c):
                return (
                    index[mode, c, grid + "_" + scale][metric]
                    - index[mode, c, "base_" + scale][metric]
                )

            f = [effect("full", c) for c in CORE]
            b = [effect("fine", c) for c in CORE]
            d = [x - y for x, y in zip(f, b, strict=True)]
            out["interaction"].append(
                dict(
                    mode=mode,
                    grid=grid,
                    metric=metric,
                    full_change=mean(f),
                    fine_change=mean(b),
                    **interval(CORE, d),
                )
            )


def stats(out):
    index = {(r["mode"], r["case"], r["arm"]): r for r in out["episodes"]}
    assert len(index) == len(out["episodes"])
    for mode in LIMITS:
        for panel, seeds, grids in [("all64", CASES, ("auto",)), ("shared32", CORE, GRIDS)]:
            for grid in grids:
                for scale in ("full", "fine"):
                    arm = grid + "_" + scale
                    out["summary"].append(
                        summarize([index[mode, c, arm] for c in seeds], mode, arm, panel)
                    )
                paired(out, index, mode, grid, seeds, panel)
            out["summary"].append(
                summarize([index[mode, c, "cem"] for c in seeds], mode, "cem", panel)
            )
        factorial(out, index, mode)
    primary = [
        r
        for r in out["paired"]
        if (r["mode"], r["panel"], r["subset"]) == ("main", "all64", "all")
        and r["metric"] in PRIMARY
    ]
    assert len(primary) == 3
    for z, p in zip(primary, holm([r["p"] for r in primary]), strict=True):
        z["holm"] = p

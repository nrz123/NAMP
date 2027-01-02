"""Held-out reliability and within-start ranking of fixed feedback policies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight259_risk import jobs
from scenarios.flight259 import forecast

METRICS = ("success", "post", "cross")


def rows(folder, stem):
    with (folder / (stem + ".csv")).open() as fp:
        for r in csv.DictReader(fp):
            n = int(r["draws"])
            assert n == 8 and sum(int(r[k]) for k in ("success", "post", "other")) == n
            values = json.loads(r["features"])
            yield dict(
                key=(r["scene"], int(r["seed"]), r["task"], int(r["policy"]), int(r["offset"])),
                seed=int(r["seed"]),
                nominal=int(values[1]),
                plane=not values[8],
                observed=np.array([int(r[m]) / n for m in METRICS]),
                p=np.array(forecast(values)),
            )


def logged(source):
    table = {}
    for scene, seed, task, z in jobs(source, "R259"):
        for i, n, h, u, v, c, *_ in z["route"]["prefix"]:
            table[(scene, seed, task, i, n)] = (u, v, c)
        for i, h, u, v, c, *_ in z["route"]["root"]:
            table[(scene, seed, task, i, 0)] = (u, v, c)
    return table


def grouped(seeds, diffs):
    sums = Counter()
    for s, x in zip(seeds, diffs, strict=True):
        sums[s] += x
    counts = Counter(seeds)
    weights = np.random.default_rng(259).multinomial(
        len(counts), [1 / len(counts)] * len(counts), 20000
    )
    samples = (weights @ np.array(list(sums.values()))) / (
        weights @ np.array(list(counts.values()))
    )
    return np.quantile(samples, [0.025, 0.975])


def brier(y, q):
    # y is the average of eight indicators. Retain the within-policy variance.
    return y * (1 - q) ** 2 + (1 - y) * q**2


def score(train, test):
    for group in ("root", "suffix"):
        for subset in ("all", "nominal_hit"):
            for j, name in enumerate(METRICS):

                def chosen(row):
                    return (
                        (row["key"][-1] > 0) == (group == "suffix")
                        and (subset == "all" or row["nominal"])
                        and (name != "cross" or row["plane"])
                    )

                reference = [x for x in train if chosen(x)]
                targets = [x for x in test if chosen(x)]
                assert reference and targets
                rate = np.mean([x["observed"][j] for x in reference])
                y = np.array([x["observed"][j] for x in targets])
                p = np.array([x["p"][j] for x in targets])
                seeds = [x["seed"] for x in targets]
                model = brier(y, p)
                null = brier(y, rate)
                lo, hi = grouped(seeds, model - null)
                yield dict(
                    group=group,
                    subset=subset,
                    event=name,
                    n=len(y),
                    seeds=len(set(seeds)),
                    predicted=p.mean(),
                    observed=y.mean(),
                    reference=rate,
                    model_brier=model.mean(),
                    constant_brier=null.mean(),
                    difference=(model - null).mean(),
                    lo=lo,
                    hi=hi,
                )


def ranking(test):
    # Descriptive comparison on exactly the same initial wind draws and starts.
    groups = defaultdict(list)
    for r in test:
        if r["nominal"] and not r["key"][-1]:
            groups[r["key"][:3]].append(r)
    for k, options in sorted(groups.items()):
        if len(options) < 2:
            continue

        def value(r):
            u, v, c = r["p"]
            return 0.18 * (u - v) + 0.05 * (c - 1.0)

        high = max(options, key=value)
        low = min(options, key=value)
        if value(high) == value(low):
            continue
        h, lower = high["observed"], low["observed"]
        yield dict(
            scene=k[0],
            seed=k[1],
            task=k[2],
            choices=len(options),
            high_id=high["key"][3],
            low_id=low["key"][3],
            goal_high=h[0],
            goal_low=lower[0],
            post_high=h[1],
            post_low=lower[1],
        )


def audit(source, out):
    folder = source / "validation"
    train = list(rows(folder, "train"))
    test = list(rows(folder, "test"))
    assert {r["seed"] for r in train}.isdisjoint(r["seed"] for r in test)
    expected = logged(source)
    chosen = []
    for r in test:
        if r["key"] in expected:
            np.testing.assert_allclose(r["p"], expected.pop(r["key"]), rtol=0, atol=1.0e-10)
            chosen.append(r)
    assert not expected
    out.mkdir(exist_ok=True, parents=True)
    stats = list(score(train, chosen))
    write(out / "reliability.csv", stats)
    ranks = list(ranking(chosen))
    write(out / "ranking.csv", ranks)
    effects = []
    seeds = [r["seed"] for r in ranks]
    for metric in ("goal", "post"):
        a, b = [
            np.array([r[metric + "_" + suffix] for r in ranks]) for suffix in ("high", "low")
        ]
        lo, hi = grouped(seeds, a - b)
        effects.append(
            dict(
                metric=metric,
                tasks=len(seeds),
                seeds=len(set(seeds)),
                high=a.mean(),
                low=b.mean(),
                difference=(a - b).mean(),
                lo=lo,
                hi=hi,
            )
        )
    write(out / "rank_effects.csv", effects)
    print("matched", len(chosen), "of", len(test), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    audit(a.source, a.out)

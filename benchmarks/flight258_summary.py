"""Trajectory replay and blocked inference. Timing profiles retain all interrupted cases."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import (
    flight250,
    flight251,
    flight252,
    flight252_shift,
    flight253,
    flight254,
    flight255,
    flight256,
    flight257,
)
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight246_summary import starts
from benchmarks.flight250_effects import estimate
from benchmarks.flight252_summary import profile, totals
from benchmarks.flight258 import ARMS, COLUMNS, NAMP, SCOPES, cases
from benchmarks.flight258_audit import EXTRA, checked

BATCHES = tuple((name, ((name, ids),)) for name, ids in SCOPES) + (
    ("persistent_combined", SCOPES[:2]),
    ("original", SCOPES[:6]),
    ("shifted", SCOPES[6:]),
    ("all", SCOPES),
)


def resources(name, strata, episodes, *, comparison="R258", arms=ARMS):
    # Ratios of totals. Retained reachability uses all decisions after the first.
    seeds = [s for _, ids in strata for s in ids]
    rng = np.random.default_rng(257)
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in strata]
    )
    sums = defaultdict(Counter)
    for r in episodes:
        sums[r["seed"], r["arm"]].update(
            {k: r[k] or 0 for k in ("calls", "cpu", "slots", "retained", "clear")}
        )
    for a in arms:
        if a == comparison:
            continue
        fields = ["calls", "cpu"]
        if a in NAMP:
            fields += ["retained", "clear"]
        for k in fields:
            matrix = np.array(
                [[sums[s, v][m] for v in (a, comparison) for m in (k, "slots")] for s in seeds]
            )
            samples = (weights @ matrix).reshape(-1, 2, 2)
            observed = matrix.sum(axis=0).reshape(2, 2)
            if k in ("calls", "cpu"):
                effect = 100 * (observed[1, 0] / observed[0, 0] - 1)
                draws = 100 * (samples[:, 1, 0] / samples[:, 0, 0] - 1)
                unit = "percent"
            else:
                effect = 100 * np.diff(observed[:, 0] / observed[:, 1])[0]
                draws = 100 * np.diff(samples[:, :, 0] / samples[:, :, 1], axis=1).ravel()
                unit = "pp"
            lo, hi = np.quantile(draws, [0.025, 0.975])
            yield dict(
                scope=name,
                reference=a,
                comparison=comparison,
                metric=k,
                unit=unit,
                change=effect,
                lo=lo,
                hi=hi,
            )


def analyze(episodes, pairs, first, out):
    summary, contrasts, limits, bounds = [], [], [], []
    for name, strata in BATCHES:
        ids = {s for _, seeds in strata for s in seeds}
        for a in ARMS:
            part = [r for r in episodes if r["seed"] in ids and r["arm"] == a]
            assert len(part) == len(ids) * 4
            summary.append(totals(name, a, part))
            limits.extend(profile(name, a, part))
        for a, b in [(v, "R258") for v in ARMS if v != "R258"] + EXTRA:
            diff = [
                r
                for r in pairs
                if r["seed"] in ids and r["reference"] == a and r["comparison"] == b
            ]
            contrasts.append(dict(scope=name, **estimate(diff, strata)))
        if len(strata) > 1:
            bounds.extend(resources(name, strata, episodes))
            for a, b in EXTRA:
                bounds.extend(resources(name, strata, episodes, comparison=b, arms=(a,)))
    for reference in NAMP[:-1]:
        contrast = next(
            r
            for r in contrasts
            if r["scope"] == "all" and r["reference"] == reference and r["comparison"] == "R258"
        )
        assert sum(r[reference + "_diff"] > 0 for r in first) == contrast["changed"]
        assert sum(r[reference + "_gain"] > 0 for r in first) == contrast["gained"]
        assert sum(r[reference + "_gain"] < 0 for r in first) == contrast["lost"]
    for label, rows in (
        ("episodes", episodes),
        ("pairs", pairs),
        ("first", first),
        ("summary", summary),
        ("contrasts", contrasts),
        ("limits", limits),
        ("resources", bounds),
    ):
        write(out / (label + ".csv"), rows)


def archive(root, out):
    data = trials(root.glob("*.csv"), COLUMNS)
    assert len(data) == 960 * len(ARMS)
    dest = out / "traces"
    dest.mkdir(exist_ok=True, parents=True)
    for a in ARMS:
        batch = []
        size = index = 0
        for key, seq in sorted(data.items()):
            if key[3] != a:
                continue
            batch.extend(seq)
            size += sum(len(",".join(r.values())) + r["audit"].count('"') + 10 for r in seq)
            if size >= 780000:
                write(dest / f"{a}_{index:02}.csv", batch)
                batch = []
                size = 0
                index += 1
        if batch:
            write(dest / f"{a}_{index:02}.csv", batch)


def audit(root, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    data = trials(root.glob("*.csv"), COLUMNS)
    keys = sorted((name, s, t) for i in range(8) for name, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 960
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    jobs = [(k, {a: data[(*k, a)] for a in ARMS}) for k in keys]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(checked, jobs, chunksize=4)
    now = starts(cases)
    assert len(now) == 480
    for past in (
        flight255,
        flight256,
        flight257,
        flight254,
        flight253,
        flight252_shift,
        flight252,
        flight251,
        flight250,
    ):
        assert now.isdisjoint(starts(past.cases))
    records = [[r for result in results for r in result[i]] for i in range(3)]
    analyze(*records, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    if args.archive:
        archive(args.source, args.output)
    else:
        audit(args.source, args.output, args.workers)

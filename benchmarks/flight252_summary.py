"""Trajectory replay and blocked inference. Timing profiles retain all interrupted cases."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight249_summary as historic
from benchmarks import flight250_summary as earlier
from benchmarks import flight251 as prior
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight246_summary import starts
from benchmarks.flight250_effects import estimate
from benchmarks.flight252 import ARMS, CALL_LIMITS, COLUMNS, CPU_MS, SCOPES, cases
from benchmarks.flight252_audit import FIELDS, checked
from benchmarks.flight252_serial import GROUP
from benchmarks.flight252_shoot import SHOTS

BATCHES = tuple((name, ((name, ids),)) for name, ids in SCOPES) + (
    ("persistent_combined", SCOPES[:2]),
    ("all", SCOPES),
)


def totals(group, a, records):
    n = len(records)
    outcomes = Counter(r["outcome"] for r in records)
    metrics = ("executed", "calls", "cpu", "over150ms", *FIELDS)
    return dict(
        scope=group,
        arm=a,
        n=n,
        success=outcomes["success"],
        post=outcomes["post"],
        boundary=outcomes["boundary"],
        limit=outcomes["limit"],
        cuts=outcomes["cpu"] + outcomes["calls"],
        **{
            k: round(sum(r[k] for r in records), 8) if records[0][k] != "" else ""
            for k in metrics
        },
    )


def profile(group, arm, rows):
    # The executed controller is blind to these stricter deadlines. Stopping its trace
    # at the first missed deadline gives exactly the binary success under that rule.
    for field, levels in (
        ("max_calls", CALL_LIMITS),
        ("max_cpu", CPU_MS),
        ("calls", (750, 1000, 1250, 1500, 2000, 3000, 5000)),
        ("cpu", (200, 300, 400, 500, 750, 1000, 1500)),
    ):
        for limit in levels:
            bound = limit / 1000 if "cpu" in field else limit
            within = [
                r for r in rows if r[field] <= bound and r["outcome"] not in ("calls", "cpu")
            ]
            yield dict(
                scope=group,
                arm=arm,
                metric=field,
                unit="ms" if "cpu" in field else "calls",
                cap=limit,
                n=len(rows),
                breach=len(rows) - len(within),
                success=sum(r["outcome"] == "success" for r in within),
            )


def resources(name, strata, episodes, *, arms=GROUP):
    # Ratios of totals. Retained reachability uses all decisions after the first.
    seeds = [s for _, ids in strata for s in ids]
    rng = np.random.default_rng(252)
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in strata]
    )
    sums = defaultdict(Counter)
    for r in episodes:
        sums[r["seed"], r["arm"]].update(
            {k: r[k] or 0 for k in ("calls", "cpu", "slots", "retained", "clear")}
        )
    for a in arms:
        if a == "R252":
            continue
        fields = ["calls", "cpu"]
        if a == "R251":
            fields += ["retained", "clear"]
        for k in fields:
            matrix = np.array(
                [[sums[s, v][m] for v in (a, "R252") for m in (k, "slots")] for s in seeds]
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
                comparison="R252",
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
        for a in GROUP:
            part = [r for r in episodes if r["seed"] in ids and r["arm"] == a]
            assert len(part) == len(ids) * 4
            summary.append(totals(name, a, part))
            if a != "R252":
                diff = [r for r in pairs if r["seed"] in ids and r["reference"] == a]
                contrasts.append(dict(scope=name, **estimate(diff, strata)))
            limits.extend(profile(name, a, part))
        if len(strata) > 1:
            bounds.extend(resources(name, strata, episodes))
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


def archive(root, shots, out):
    # Deterministic short files keep all decision fields in the versioned dataset.
    for name, src, arms in (("traces", root, ARMS), ("shooting", shots, SHOTS)):
        data = trials(src.glob("*.csv"), COLUMNS)
        assert len(data) == 960 * len(arms)
        assert {k[3] for k in data} == set(arms)
        dest = out / name
        dest.mkdir(exist_ok=True, parents=True)
        for a in arms:
            batch = []
            size = index = 0
            for key, seq in sorted(data.items()):
                if key[3] != a:
                    continue
                batch.extend(seq)
                size += sum(len(str(r)) for r in seq)
                if size >= 1800000:
                    write(dest / f"{a}_{index:02}.csv", batch)
                    batch = []
                    size = 0
                    index += 1
            if batch:
                write(dest / f"{a}_{index:02}.csv", batch)


def audit(root, shots, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    data = trials(root.glob("*.csv"), COLUMNS)
    aug = trials(shots.glob("*.csv"), COLUMNS)
    keys = sorted((name, s, t) for i in range(8) for name, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 960
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    assert set(aug) == {(*k, a) for k in keys for a in SHOTS}
    data.update(aug)
    jobs = [(k, {a: data[(*k, a)] for a in GROUP}) for k in keys]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(checked, jobs, chunksize=4)
    now = starts(cases)
    assert len(now) == 480
    for past in (
        prior.cases,
        earlier.cases,
        historic.cases,
        historic.previous,
        historic.prior.previous,
        historic.prior.confirmation,
    ):
        assert now.isdisjoint(starts(past))
    records = [[r for result in results for r in result[i]] for i in range(3)]
    analyze(*records, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("supplement", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    if args.archive:
        archive(args.source, args.supplement, args.output)
    else:
        audit(args.source, args.supplement, args.output, args.workers)

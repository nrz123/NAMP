"""One real innovation, then zero further wind. Score without changing executed actions."""

import argparse
import json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight251_checks as checks
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight248_support import decode, repeat
from benchmarks.flight251 import COLUMNS, SCOPES, cases, designs
from namp.rolling_recovery import programs
from scenarios.flight251 import ChanceFlight


def evaluate(job):
    key, seq = job
    name, seed, task = key
    env = dict(designs())[name](seed, task)
    env.ceiling = 8000
    g = ChanceFlight(env)
    prior = None
    forecasts = {}
    records = []
    for i, r in enumerate(seq, 1):
        if r["cut"]:
            break
        z = read(r).get("roll")
        left = env.limit - env.steps
        env.step(action(r))
        current = decode(json.loads(r["policy"])) if r["policy"] else None
        if z and z["chosen"] >= 0 and not int(r["event"]):
            # All accepted rolls have a physical goal witness. The kick cannot
            # change a first-step terminal label in this flight task.
            assert current and z["rows"][z["chosen"]][1] >= 2
            forecasts[i, 0] = env.s.copy(), current
            score = ""
            fallback = ""
            if z["draws"]:
                index = z["ids"].index(z["chosen"])
                score = sum(v != 1 for v in z["draws"][index][0])
                if z["backup"]:
                    variants = list(programs(left, z["section"][3], z["bias"]))
                    checks.extend(z, variants, prior, left)
                    src = z["sources"][z["ids"][1 - index]]
                    second = prior if src == -1 else variants[src]
                    if second.remaining > 1:
                        forecasts[i, 1] = env.s.copy(), second.advance()
                        fallback = sum(v == 1 for v in z["backup"][index][0])
            records.append(
                dict(
                    scene=name,
                    seed=seed,
                    task=task,
                    step=i,
                    reason=z["reason"] or "unchecked",
                    bad_draws=score,
                    backup_draws=fallback,
                    gap=z["rows"][z["chosen"]][2],
                )
            )
        prior = current
    # State-feedback controllers depend on the target and current physical
    # state. Drift estimates affect proposals only, not a stored control law.
    outcomes = repeat(env, g, forecasts)
    for row in records:
        i = row["step"]
        row["lost"] = int(outcomes[i, 0][0] != 1)
        row["backup_reaches"] = int(outcomes[i, 1][0] == 1) if (i, 1) in outcomes else ""
    return records


def metrics(name, records):
    for k in ("unchecked", 0, 1, 2, "flagged", "all_checked"):
        if k == "unchecked":
            rows = [r for r in records if r["bad_draws"] == ""]
        elif k == "flagged":
            rows = [r for r in records if r["bad_draws"] in (1, 2)]
        elif k == "all_checked":
            rows = [r for r in records if r["bad_draws"] != ""]
        else:
            rows = [r for r in records if r["bad_draws"] == k]
        backup = [r for r in rows if r["backup_reaches"] != ""]
        yield dict(
            scope=name,
            bad_draws=k,
            n=len(rows),
            lost=sum(r["lost"] for r in rows),
            with_backup=len(backup),
            lost_with_backup=sum(r["lost"] for r in backup),
            recoverable=sum(r["lost"] and r["backup_reaches"] for r in backup),
        )


def contrast(name, keys, records):
    # Paired seed-cluster resampling of differences in observed failure rates.
    data = defaultdict(lambda: np.zeros((2, 2)))
    for r in records:
        if r["bad_draws"] != "":
            data[r["seed"]][int(r["bad_draws"] > 0)] += [r["lost"], 1]
    matrix = np.array([data[s] for s in keys])
    weights = np.random.default_rng(251).multinomial(
        len(keys), [1 / len(keys)] * len(keys), 20000
    )
    samples = (weights @ matrix.reshape(len(keys), 4)).reshape(-1, 2, 2)
    samples = samples[(samples[:, :, 1] > 0).all(axis=1)]
    if not len(samples):
        return dict(scope=name, clear="", flagged="", pp="", lo="", hi="")
    rates = 100 * samples[:, :, 0] / samples[:, :, 1]
    lo, hi = np.quantile(rates[:, 1] - rates[:, 0], [0.025, 0.975])
    totals = matrix.sum(axis=0)
    a, b = 100 * totals[:, 0] / totals[:, 1]
    return dict(scope=name, clear=a, flagged=b, pp=b - a, lo=lo, hi=hi)


def analyze(source, out, workers):
    data = trials(source.glob("*.csv"), COLUMNS)
    keys = sorted((n, s, t) for i in range(8) for n, _, s, t, _ in cases(i))
    jobs = [(key, data[(*key, "R251")]) for key in keys]
    assert len(jobs) == 832 and all(seq for _, seq in jobs)
    with get_context("fork").Pool(workers) as pool:
        rows = [r for x in pool.map(evaluate, jobs, chunksize=8) for r in x]
    totals = []
    effects = []
    for name, seeds in (*SCOPES, ("persistent_combined", (*SCOPES[0][1], *SCOPES[1][1]))):
        group = [r for r in rows if r["seed"] in seeds]
        totals.extend(metrics(name, group))
        effects.append(contrast(name, seeds, group))
    totals.extend(metrics("all", rows))
    out.mkdir(exist_ok=True, parents=True)
    write(out / "postkick.csv", rows)
    write(out / "calibration.csv", totals)
    write(out / "separation.csv", effects)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    analyze(args.source, args.output, args.workers)

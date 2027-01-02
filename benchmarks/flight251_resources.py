"""Fixed-mix paired costs, trajectory outcomes and reachability by seed."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight250_effects import read
from benchmarks.flight251 import ARMS, NAMP, SCOPES
from benchmarks.flight251_summary import REFS


def resource_contrasts(episodes, scopes):
    # Reuse the same multiplicities for all metrics within each stratum.
    rng = np.random.default_rng(251)
    sums = defaultdict(Counter)
    for r in episodes:
        if r["outcome"] in ("cpu", "calls"):
            raise ValueError("use the cut-aware per-batch estimates for interrupted runs")
        sums[int(r["seed"]), r["arm"]].update(
            {
                k: float(r[k] or 0)
                for k in ("calls", "cpu", "over150ms", "still_reaches", "carry_slots")
            }
        )
    seeds = [s for _, ids in scopes for s in ids]
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in scopes]
    )
    for ref in REFS:
        for metric in ("calls", "cpu", "over150ms", "still_reaches"):
            if metric == "still_reaches" and ref not in NAMP:
                continue
            table = np.array(
                [
                    [sums[s, a][k] for a in (ref, "R251") for k in (metric, "carry_slots")]
                    for s in seeds
                ]
            )
            samples = (weights @ table).reshape(-1, 2, 2)
            totals = table.sum(axis=0).reshape(2, 2)
            if metric == "still_reaches":
                rates = samples[:, :, 0] / samples[:, :, 1]
                x, y = 100 * totals[:, 0] / totals[:, 1]
                shift = y - x
                delta = 100 * (rates[:, 1] - rates[:, 0])
                unit = "pp"
            else:
                x, y = totals[:, 0]
                if not x:
                    continue
                shift = 100 * (y / x - 1)
                nonzero = samples[samples[:, 0, 0] > 0, :, 0]
                delta = 100 * (nonzero[:, 1] / nonzero[:, 0] - 1)
                unit = "percent"
            lo, hi = np.quantile(delta, [0.025, 0.975])
            yield dict(
                reference=ref,
                metric=metric,
                before=x,
                after=y,
                unit=unit,
                change=shift,
                lo=lo,
                hi=hi,
            )


def analyze(source, out):
    episodes = read(source, "episodes")
    assert len(episodes) == 832 * len(ARMS)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for arm in ARMS:
        a = [r for r in episodes if r["arm"] == arm]
        counts = Counter(r["outcome"] for r in a)
        fields = "executed calls cpu over150ms full first_cpu first_calls first_late first_graph later_full_cpu later_full_calls later_graph fine_goal coarse_goal roll_calls roll_checks roll_stress carry_slots still_reaches".split()
        totals = {
            k: round(sum(float(r[k]) for r in a), 8) if a[0][k] != "" else "" for k in fields
        }
        records.append(
            dict(
                arm=arm,
                n=len(a),
                success=counts["success"],
                post=counts["post"],
                limit=counts["limit"],
                boundary=counts["boundary"],
                cuts=counts["calls"] + counts["cpu"],
                **totals,
            )
        )
    write(out / "totals.csv", records)
    if not any(r["cuts"] for r in records):
        write(
            out / "resource_intervals.csv",
            [
                dict(scope=name, **r)
                for name, scopes in (("persistent_combined", SCOPES[:2]), ("all", SCOPES))
                for r in resource_contrasts(episodes, scopes)
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    analyze(args.source, args.output)

"""Estimate effects in the observed mix, with fixed stratum sizes and paired seed blocks."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight247_summary import sign_test
from benchmarks.flight250 import COLUMNS, NAMP, SCOPES
from benchmarks.flight250_summary import REFS


def read(folder, table):
    with (folder / (table + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def estimate(rows, scopes):
    by_seed = Counter()
    for r in rows:
        by_seed[int(r["seed"])] += int(r["gain"])
    assert Counter(int(r["seed"]) for r in rows) == {
        seed: 4 for _, seeds in scopes for seed in seeds
    }
    rng = np.random.default_rng(250)
    samples = np.zeros(20000)
    for _, seeds in scopes:
        samples += rng.choice([by_seed[s] for s in seeds], (len(samples), len(seeds))).sum(
            axis=1
        )
    lo, hi = np.quantile(100 * samples / len(rows), [0.025, 0.975])
    return dict(
        reference=rows[0]["reference"],
        comparison=rows[0]["comparison"],
        seeds=len(by_seed),
        pairs=len(rows),
        cuts=sum(int(r["cut"]) for r in rows),
        changed=sum(int(r["action_step"]) > 0 for r in rows),
        gained=sum(int(r["gain"]) > 0 for r in rows),
        lost=sum(int(r["gain"]) < 0 for r in rows),
        pp=100 * sum(by_seed.values()) / len(rows),
        lo=lo,
        hi=hi,
        sign_p=sign_test([dict(r, gain=int(r["gain"])) for r in rows]),
    )


def mechanism(rows):
    x = [r for r in rows if int(r["expanded"])]

    def total(k):
        return sum(int(r[k]) for r in x)

    def mean(k):
        return np.mean([float(r[k]) for r in x]) if x else ""

    first = [r for r in x if int(r["changed"])]
    later = [r for r in x if int(r["action_step"]) > int(r["step"])]
    assert len(first) + len(later) == sum(int(r["action_step"]) > 0 for r in x)
    return dict(
        full=len(rows),
        expanded=len(x),
        span_increased=sum(float(r["span_gain"]) > 0 for r in x),
        beyond_1m=sum(float(r["R250_span"]) >= 1 for r in x),
        target=total("target_change"),
        pool=total("pool_change"),
        root=total("root_score_change"),
        feedback=total("feedback_change"),
        immediate=len(first),
        later=len(later),
        immediate_gained=sum(int(r["gain"]) > 0 for r in first),
        immediate_lost=sum(int(r["gain"]) < 0 for r in first),
        later_gained=sum(int(r["gain"]) > 0 for r in later),
        later_lost=sum(int(r["gain"]) < 0 for r in later),
        **{
            a + "_" + k: mean(a + "_" + k)
            for a in ("R250L", "R250")
            for k in ("coarse05", "span", "coarse_goal", "witness_decisions", "cpu", "calls")
        },
    )


def warnings(folder, *, arms=NAMP):
    """Absence of a nominal goal witness is known after planning, before execution."""
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    for r in read(folder, "episodes"):
        if r["arm"] not in arms or r["outcome"] in ("cpu", "calls"):
            continue
        key = r["scene"], int(r["seed"]), r["task"], r["arm"]
        rows = data[key]
        misses = [not (int(x["screen_hits"]) or int(x["witness_decisions"])) for x in rows]
        last = max((i + 1 for i, m in enumerate(misses) if not m), default=0)
        first = next((i + 1 for i, m in enumerate(misses) if m), 0)
        double = next((i + 1 for i in range(1, len(rows)) if misses[i] and misses[i - 1]), 0)
        assert len(rows) - last == int(r["unsupported_tail"]) and bool(double) == bool(
            int(r["missing_run"])
        )
        yield dict(
            scene=key[0],
            seed=key[1],
            task=key[2],
            arm=key[3],
            outcome=r["outcome"],
            steps=len(rows),
            first=first,
            first_lead=len(rows) - first if first else "",
            double=double,
            double_lead=len(rows) - double if double else "",
            last_hit=last,
            tail=len(rows) - last,
        )


def warning_summary(signals, *, arms=NAMP):
    for arm in arms:
        for label in ("success", "post", "limit", "boundary", "fail"):
            group = [
                r
                for r in signals
                if r["arm"] == arm
                and (r["outcome"] == label or label == "fail" and r["outcome"] != "success")
            ]
            count = {}
            for k in ("first", "double"):
                leads = [r[k + "_lead"] for r in group if r[k]]
                count[k] = len(leads)
                count[k + "_lead2"] = sum(t >= 2 for t in leads)
                count[k + "_lead3"] = sum(t >= 3 for t in leads)
            yield dict(
                arm=arm,
                outcome=label,
                n=len(group),
                **count,
                tail2=sum(r["tail"] >= 2 for r in group),
            )


def analyze(source, out):
    out.mkdir(exist_ok=True, parents=True)
    paired = read(source, "pairs")
    drift = read(source, "drift_pairs")
    first = read(source, "first_full")
    effects = []
    impact = []
    for group, scopes in (("persistent_combined", SCOPES[:2]), ("all", SCOPES)):
        keys = {s for _, seeds in scopes for s in seeds}
        for data in ([r for r in paired if r["reference"] == a] for a in REFS):
            effects.append(
                dict(
                    scope=group, **estimate([r for r in data if int(r["seed"]) in keys], scopes)
                )
            )
        effects.append(
            dict(scope=group, **estimate([r for r in drift if int(r["seed"]) in keys], scopes))
        )
    for group, seeds in SCOPES:
        impact.append(
            dict(scope=group, **mechanism([r for r in first if int(r["seed"]) in seeds]))
        )
    impact.append(dict(scope="all", **mechanism(first)))
    write(out / "pooled.csv", effects)
    write(out / "impact.csv", impact)
    signals = list(warnings(source))
    write(out / "warnings.csv", signals)
    write(out / "lead.csv", list(warning_summary(signals)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    analyze(args.source, args.out)

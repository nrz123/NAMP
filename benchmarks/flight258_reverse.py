"""Sensitivity of the 150 ms deadline to a second run with reversed arm order."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight249_serial import rerun
from benchmarks.flight250_effects import estimate, read
from benchmarks.flight256_repeats import FIELDS
from benchmarks.flight258 import ARMS, SCOPES
from benchmarks.flight258_caps import CAPS, N, design, dispatch


def backwards(parity):
    for name, cls, seed, task, order in design(parity):
        yield name, cls, seed, task, [a for a in reversed(order) if a.endswith("_cpu")]


def save(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for i in range(2):
        with (source / f"stream{i}.csv").open(newline="") as fp:
            write(
                dest / f"reverse{i}.csv",
                [{k: r[k] for k in FIELDS} for r in csv.DictReader(fp)],
            )


def verify(source, dest):
    traces = trials(source.glob("reverse[01].csv"), FIELDS)
    keys = [
        (scene, cls, seed, task)
        for parity in (0, 1)
        for scene, cls, seed, task, _ in backwards(parity)
    ]
    assert len(traces) == len(keys) * len(ARMS) == N * len(ARMS)
    calls, cpu = CAPS["cpu"]
    statuses = {}
    counts = []
    for arm in ARMS:
        results = Counter()
        for name, cls, seed, task in keys:
            seq = traces[name, seed, task, arm + "_cpu"]
            for row in seq:
                assert int(row["calls"]) <= calls
                assert row["cut"] or float(row["cpu"]) <= cpu
            outcome, _ = replay(cls, seed, task, arm, seq)
            statuses[name, seed, task, arm] = outcome
            results[outcome] += 1
            if len(seq) == 1 and outcome == "cpu":
                results["first_cut"] += 1
        counts.append(
            dict(
                arm=arm,
                n=N,
                **{
                    k: results[k]
                    for k in (
                        "success",
                        "post",
                        "boundary",
                        "limit",
                        "calls",
                        "cpu",
                        "first_cut",
                    )
                },
            )
        )
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "reverse_summary.csv", counts)
    strata = [(s, ids[:2]) for s, ids in SCOPES]
    contrasts = []
    for ref in ARMS:
        if ref == "R258":
            continue
        for metric in ("success", "within_cpu"):
            group = []
            for name, _, seed, task in keys:
                a, b = (statuses[name, seed, task, k] for k in (ref, "R258"))
                if metric == "success":
                    delta = int(b == "success") - int(a == "success")
                else:
                    delta = int(a == "cpu") - int(b == "cpu")
                group.append(
                    dict(
                        seed=seed,
                        reference=ref,
                        comparison="R258",
                        gain=delta,
                        action_step=0,
                        cut=int("cpu" in (a, b)),
                    )
                )
            record = estimate(group, strata)
            record.pop("changed")
            contrasts.append(dict(metric=metric, **record))
    write(dest / "reverse_contrasts.csv", contrasts)
    if (source / "episodes.csv").exists():
        old = [r for r in read(source, "episodes") if r["budget"] == "cpu"]
        assert len(old) == len(statuses)
        changed = []
        for arm in ARMS:
            outcome = Counter()
            for r in old:
                if r["arm"] == arm:
                    new = statuses[r["scene"], int(r["seed"]), r["task"], arm]
                    outcome[r["outcome"] == "cpu", new == "cpu"] += 1
            changed.append(
                dict(
                    arm=arm,
                    both=outcome[True, True],
                    only_original=outcome[True, False],
                    only_reversed=outcome[False, True],
                    neither=outcome[False, False],
                )
            )
        write(dest / "reverse_overlap.csv", changed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.source, design=backwards, rollout=dispatch)
        save(args.source, args.dest)
        verify(args.dest, args.dest)
    else:
        verify(args.source, args.dest)

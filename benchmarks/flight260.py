"""Frozen R256 with two original references on three untouched cohorts."""

import argparse
import json
import os
from collections import Counter
from itertools import permutations
from pathlib import Path

from benchmarks import flight240, flight256
from benchmarks.flight237 import TASKS
from experiments.hover180 import read

ARMS = ("R256", "D24", "S12")
ORDERS = tuple(permutations(ARMS))
BATCHES = ("A", "B", "C")
COLUMNS = flight240.COLUMNS
CHECKPOINTS = (
    ("a", "5b504c59ea9e9d91d477b6e406f70eb9b894d50f3ae5fe6bab1eb4d484cb68da", 53301),
    ("b", "0f528d60ebff85f0f37992981a7d0b8d35cbdf23729787018e5c2c797aadec90", 51241),
)
STRATA = tuple((name, len(ids)) for name, ids in flight256.SCOPES)


def scopes(batch):
    start = 360101 + 10000 * BATCHES.index(batch)
    return tuple(
        (name, range(start + 1000 * i, start + 1000 * i + n))
        for i, (name, n) in enumerate(STRATA)
    )


def cases(batch, shard):
    """Keep the original stratum weights. Counterbalance all six execution orders."""
    groups = dict(scopes(batch))
    k = 0
    for name, cls in flight256.designs():
        if name.startswith(("low", "high")):
            seeds = groups[name[:-2]]
        elif name.startswith("ar"):
            seeds = (*groups["persistent"], *groups["replication"])
        elif name.startswith("gust"):
            seeds = groups["independent"]
        elif name.startswith("calm"):
            seeds = groups["calm"]
        elif name.startswith("far"):
            seeds = groups["distant"]
        else:
            seeds = groups["transfer"]
        for s in seeds[shard::8]:
            for t in TASKS:
                order = ORDERS[(k + shard + 2 * BATCHES.index(batch)) % 6]
                yield name, cls, s, t, order
                k += 1
    assert k == 120


def design(batch):
    return [case for i in range(8) for case in cases(batch, i)]


def check_stream(root, parity):
    stream, digest, total = CHECKPOINTS[parity]
    info = read(root / "followup" / "factors" / stream / "training.json.gz")["end"]
    assert info["state_sha256"] == digest and info["contexts"] == total


def run(base, folder, shard):
    available = sorted(os.sched_getaffinity(0))
    core = available[shard % len(available)]
    os.sched_setaffinity(0, {core})
    assert len(base.tree) == CHECKPOINTS[shard % 2][2] and base.C.embed.in_features == 15
    for batch in BATCHES:
        dataset = list(cases(batch, shard))
        assert Counter(x[-1] for x in dataset) == {order: 20 for order in ORDERS}
        path = folder / batch
        path.mkdir(exist_ok=True, parents=True)
        if (path / f"{shard}.csv").exists():
            raise FileExistsError("Use an empty output directory.")
        flight240.run(base, path, shard, design=lambda _: dataset, rollout=flight256.flight)
        assert len(base.tree) == CHECKPOINTS[shard % 2][2]
        print(
            json.dumps(dict(batch=batch, shard=shard, core=core, tasks=len(dataset))),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    opt = ap.parse_args()
    check_stream(opt.root, opt.parity)
    flight240.main(opt.root, opt.output, opt.parity, None, runner=run)

"""Fresh starts for R258. The external comparators use the same causal wind estimator."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING
from benchmarks.flight251_cem import rollout
from benchmarks.flight252 import designs as standard
from benchmarks.flight252_shift import designs as shifted
from experiments.flight258 import make

NAMP = ("R256", "R257", "Pace", "Trust", "R258")
ARMS = (*NAMP, "D24", "S12")
COLUMNS = prior.COLUMNS
SCOPES = (
    ("persistent", range(340101, 340149)),
    ("replication", range(341101, 341149)),
    ("independent", range(342101, 342133)),
    ("calm", range(343101, 343117)),
    ("transfer", range(344101, 344125)),
    ("distant", range(345101, 345125)),
    ("low", range(346101, 346125)),
    ("high", range(347101, 347125)),
)


def designs():
    yield from standard()
    yield from shifted()


def cases(shard):
    groups = dict(SCOPES)
    for i, (name, cls) in enumerate(designs()):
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
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = ((seed - 101) // 8 + i + 2 * j + shard) % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 32) % 2 else order[::-1]


def flight(base, scene, cls, seed, task, arm):
    if arm in NAMP:
        yield from planned(base, scene, cls, seed, task, arm, factory=make, counters=SHARING)
    elif arm in ("D24", "S12"):
        yield from rollout(base, scene, cls, seed, task, arm, rounds=1 if arm == "S12" else 2)
    else:
        raise ValueError(arm)


run = partial(prior.run, design=cases, rollout=flight)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    prior.main(args.root, args.folder, args.parity, None, runner=run)

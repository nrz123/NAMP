"""Fresh starts for R252. Both CEM populations use the same causal wind estimator."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING
from benchmarks.flight250 import designs as standard
from benchmarks.flight251_cem import rollout
from experiments.flight252 import make
from scenarios.flight252 import Calm

NAMP = ("R251", "R252")
ARMS = (*NAMP, "D8", "D24")
COLUMNS = prior.COLUMNS
SCOPES = (
    ("persistent", range(292101, 292165)),
    ("replication", range(293101, 293165)),
    ("independent", range(294101, 294133)),
    ("calm", range(295101, 295117)),
    ("transfer", range(296101, 296133)),
    ("distant", range(297101, 297133)),
)
# A frozen controller has no access to the timing/call thresholds below.
# Failure at the first missed step. No prefix credit or post-cut recovery.
CALL_LIMITS = (256, 384, 512, 768, 1024, 2000, 8000)
CPU_MS = (50, 100, 150, 250, 500, 1000, 3000)


def designs():
    for name, cls in standard():
        yield name, cls
        if name.startswith("gust"):
            yield "calm" + name[-2:], type("CalmSlot", (Calm, cls), {})


def cases(shard):
    groups = dict(SCOPES)
    for i, (name, cls) in enumerate(designs()):
        if name.startswith("ar"):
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
                k = ((seed - 101) // 8 + i + 2 * j + shard) % 4
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 32) % 2 else order[::-1]


def flight(base, scene, cls, seed, task, arm):
    if arm in NAMP:
        yield from planned(base, scene, cls, seed, task, arm, factory=make, counters=SHARING)
    elif arm in ("D8", "D24"):
        yield from rollout(base, scene, cls, seed, task, arm)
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

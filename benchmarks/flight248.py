"""R248. Interleaved main, strong-wind replication, ordinary and transfer tests."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING, DoubleWind
from benchmarks.flight247_reference import cem
from experiments.flight203 import Limited
from experiments.flight248 import make
from scenarios.flight248_courses import OffsetGates, Weave

NAMP = ("R246", "R247", "R248")
ARMS = (*NAMP, "CEM8", "CEM")
COLUMNS = prior.COLUMNS
PRIMARY = range(273101, 273165)
REPLICATION = range(274101, 274133)
ORDINARY = range(275101, 275117)
TRANSFER = range(276101, 276117)
SCOPES = (
    ("strong", PRIMARY),
    ("replication", REPLICATION),
    ("ordinary", ORDINARY),
    ("transfer", TRANSFER),
)


class Gates(DoubleWind, OffsetGates, Limited):
    pass


class Slalom(DoubleWind, Weave, Limited):
    pass


def designs():
    yield from courses()
    yield "offset", Gates
    yield "weave", Slalom


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        if name.startswith("gust"):
            seeds = (*PRIMARY, *REPLICATION)
        elif name in ("offset", "weave"):
            seeds = TRANSFER
        else:
            seeds = ORDINARY
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed + i + 2 * j) % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def flight(base, scene, cls, seed, task, arm):
    if arm in ("CEM", "CEM8"):
        yield from cem(scene, cls, seed, task, 8 if arm == "CEM8" else 24)
    elif arm in NAMP:
        yield from planned(base, scene, cls, seed, task, arm, factory=make, counters=SHARING)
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

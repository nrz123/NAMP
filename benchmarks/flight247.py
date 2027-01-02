"""Frozen five-way paired study, with two distinct transfer geometries."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight237_reference import control
from benchmarks.flight238 import courses
from benchmarks.flight246 import flight as planned
from benchmarks.flight247_reference import cem
from experiments.flight203 import Limited
from experiments.flight247 import make
from scenarios.flight_courses import GatesMixin, SlalomMixin

NAMP = ("R245", "R246", "R247")
ARMS = (*NAMP, "pool", "CEM")
SEEDS = range(269101, 269117)
STRESS = range(270101, 270165)
TRANSFER = range(271101, 271117)
SHARING = ("path_requests", "path_hits")
COLUMNS = prior.COLUMNS


class DoubleWind:
    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] *= 2.0


class Gates(DoubleWind, GatesMixin, Limited):
    pass


class Slalom(DoubleWind, SlalomMixin, Limited):
    pass


def designs():
    yield from courses()
    yield "gates", Gates
    yield "slalom", Slalom


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        if name in ("gates", "slalom"):
            seeds = TRANSFER
        else:
            seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed + i + 2 * j) % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def flight(base, scene, cls, seed, task, arm):
    if arm == "pool":
        yield from control(scene, cls, seed, task, arm)
    elif arm in ("CEM", "CEM8"):
        yield from cem(scene, cls, seed, task, 8 if arm == "CEM8" else 24)
    else:
        yield from planned(base, scene, cls, seed, task, arm, factory=make, counters=SHARING)


run = partial(prior.run, design=cases, rollout=flight)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--parity", type=int, choices=(0, 1))
    g.add_argument("--shard", type=int, choices=range(8))
    args = ap.parse_args()
    prior.main(
        args.root,
        args.output,
        args.parity if args.shard is None else args.shard % 2,
        args.shard,
        runner=run,
    )

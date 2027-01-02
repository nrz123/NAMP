"""R250. Compare serial drift and targeted coarse expansion on new flight episodes."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING, DoubleWind
from benchmarks.flight247_reference import cem
from benchmarks.flight249 import designs as standard
from experiments.flight203 import Limited
from experiments.flight250 import make
from scenarios.flight250 import LongGates, LongWeave

NAMP = ("R249", "R250L", "R250")
ARMS = (*NAMP, "CEM8", "CEM")
COLUMNS = prior.COLUMNS
PRIMARY = range(282101, 282149)
REPLICATION = range(283101, 283133)
INDEPENDENT = range(284101, 284133)
TRANSFER = range(285101, 285133)
DISTANT = range(286101, 286133)
SCOPES = (
    ("persistent", PRIMARY),
    ("replication", REPLICATION),
    ("independent", INDEPENDENT),
    ("transfer", TRANSFER),
    ("distant", DISTANT),
)


class FarGate(DoubleWind, LongGates, Limited):
    pass


class FarWeave(DoubleWind, LongWeave, Limited):
    pass


def designs():
    for name, cls in standard():
        if name.startswith(("ar", "gust")) or name in ("offset", "weave"):
            yield name, cls
    yield "far_gate", FarGate
    yield "far_weave", FarWeave


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        if name.startswith("ar"):
            seeds = (*PRIMARY, *REPLICATION)
        elif name.startswith("gust"):
            seeds = INDEPENDENT
        elif name.startswith("far"):
            seeds = DISTANT
        else:
            seeds = TRANSFER
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed // 2 + i + 2 * j) % len(ARMS)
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

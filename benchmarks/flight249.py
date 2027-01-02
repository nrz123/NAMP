"""R249. Compare demand-driven discovery with R248 and both CEM reference budgets."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING
from benchmarks.flight247_reference import cem
from benchmarks.flight248 import designs as standard
from experiments.flight249 import make
from scenarios.flight249 import PersistentGust

NAMP = ("R248", "R249")
ARMS = (*NAMP, "CEM8", "CEM")
COLUMNS = prior.COLUMNS
PRIMARY = range(277101, 277165)
REPLICATION = range(278101, 278165)
ORDINARY = range(279101, 279109)
TRANSFER = range(280101, 280133)
PERSISTENT = range(281101, 281133)
SCOPES = (
    ("strong", PRIMARY),
    ("replication", REPLICATION),
    ("ordinary", ORDINARY),
    ("transfer", TRANSFER),
    ("persistent", PERSISTENT),
)


def designs():
    yield from standard()
    for name, cls in standard():
        if name.startswith("slot"):
            yield "ar" + name[-2:], type("PersistentSlot", (PersistentGust, cls), {})


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        if name.startswith("gust"):
            seeds = (*PRIMARY, *REPLICATION)
        elif name.startswith("ar"):
            seeds = PERSISTENT
        elif name in ("offset", "weave"):
            seeds = TRANSFER
        else:
            seeds = ORDINARY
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

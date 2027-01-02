"""R241. Match velocity to prior physical arrivals without extra oracle calls."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses
from experiments.flight241 import make
from namp.entry_choice import RULES

ARMS = ("R238", "wind", "joint", *RULES, "pool")
SEEDS = range(257101, 257117)
STRESS = range(258101, 258117)
COLUMNS = prior.COLUMNS


def cases(shard):
    for i, (name, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (i * 3 + j + seed - SEEDS.start) % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def trace(log):
    if "routes" not in log:
        return prior.trace(log)
    arrivals = []
    for _, _, b, path, _ in log["routes"]:
        match = next(
            (x for x in path[2:] if all(b.lo[k] <= x[k] < b.hi[k] for k in range(3))), None
        )
        arrivals.append(None if match is None else list(map(float, match[6:9])))
    return prior.trace(dict(log, arrivals=arrivals))


flight = partial(prior.flight, factory=make, encode=trace)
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

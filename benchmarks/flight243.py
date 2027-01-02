"""Full, frozen R243 and references on interleaved, matched new starts."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses
from benchmarks.flight242 import flight as previous
from experiments.flight243 import make

ARMS = ("wind", "reach", "R242", "R243")
SEEDS = range(261101, 261117)
STRESS = range(262101, 262133)
COLUMNS = prior.COLUMNS


def cases(shard):
    for i, (name, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed - SEEDS.start + 3 * i + j) % 4
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


flight = partial(previous, factory=make)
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

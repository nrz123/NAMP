"""Full, frozen R242 and references on interleaved, matched new starts."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses, text
from benchmarks.flight238_holdout import Exact
from benchmarks.flight241 import trace
from experiments.flight242 import make

ARMS = ("wind", "reach", "rebuild", "R242")
SEEDS = range(259101, 259117)
STRESS = range(260101, 260117)
COLUMNS = prior.COLUMNS
TIMING = ("graph_ns", "retained_sources", "retained_votes", "fresh_votes", "appended_points")


def cases(shard):
    for i, (name, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed - SEEDS.start + 3 * i + j) % 4
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def flight(base, scene, cls, seed, task, arm, *, factory=make):
    env = cls(seed, task)
    p = factory(seed, env, arm, Exact)
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS) + TIMING):
        if not row["cut"]:
            row["action"] = " ".join(str(float(u)) for u in p.executed)
            row["policy"] = text(p.feedback.tolist()) if p.feedback else ""
            log = p.audit.copy()
            if row["full"]:
                log["engine"] = [int(row[k]) for k in TIMING]
            row["digest"], row["audit"] = trace(log)
        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
        yield dict(scene=scene, **row)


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

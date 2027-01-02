"""Interleaved R245 vs demand-driven NAMP with common starts and wind."""

import argparse
from functools import partial
from math import sqrt
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses, text
from benchmarks.flight238_holdout import Exact
from benchmarks.flight241 import trace
from benchmarks.flight242 import TIMING
from experiments.flight246 import make
from namp.recovery_review import RecoveryReview

ARMS = ("R245", "R246")
SEEDS = range(267101, 267117)
STRESS = range(268101, 268165)
COLUMNS = prior.COLUMNS
COUNTS = (
    "face_batches examined_faces interfaces connected_faces short_batches unresolved_faces "
    "face_fallbacks row_hits condition_hits faces_deferred interface_draws"
).split()


def cases(shard):
    for i, (name, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                flip = (seed - SEEDS.start + i + j + seed // 8) % 2
                yield name, cls, seed, task, ARMS[::-1] if flip else ARMS


class Reference(RecoveryReview):
    def initial_faces(self, p, point, exp, faces):
        p.metrics["face_batches"] += 1
        return super().initial_faces(p, point, exp, faces)

    def rows_at(self, p, point, exp):
        if (point, exp) in self.rows_cache:
            p.metrics["row_hits"] += 1
        return super().rows_at(p, point, exp)


class Measured(Exact):
    """Minimum spatial distance from the real origin to a reached coarse box."""

    def _build_levels(self, *args):
        levels, path, rescan = super()._build_levels(*args)
        for g in levels[1:]:
            chain = self.chain_cache[g, tuple(g.plan_select())]
            for j, mass in chain["arrivals"].items():
                if mass < 0.05 or j == g.root:
                    continue
                distance = 0.0
                for i, origin in enumerate(self.window.origin[:3]):
                    a, b, _ = self.window._bounds(i, g.points[j][i], g.regions.width[i])
                    distance += max(0, a - origin, origin - b) ** 2
                self.span2 = max(self.span2, distance)
        return levels, path, rescan


def flight(base, scene, cls, seed, task, arm, *, factory=make, counters=()):
    env = cls(seed, task)
    p = factory(seed, env, arm, Measured)
    if arm == "R245":
        p.updates_factory = Reference
    p.span2 = 0.0
    fields = REPORT + tuple(EXTRA + DIAGNOSTICS) + TIMING + tuple(COUNTS) + counters
    for row in evaluate(p, base, arm, fields):
        if not row["cut"]:
            row["action"] = " ".join(str(float(u)) for u in p.executed)
            row["policy"] = text(p.feedback.tolist()) if p.feedback else ""
            log = p.audit.copy()
            if row["full"]:
                if arm == "R245":
                    row["examined_faces"] = row["interfaces"]
                log["engine"] = [int(row[k]) for k in TIMING]
                log["demand"] = [int(row[k]) for k in COUNTS]
                if counters:
                    log["sharing"] = [int(row[k]) for k in counters]
                log["span"] = round(sqrt(p.span2), 8)
            row["digest"], row["audit"] = trace(log)
        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
        yield dict(scene=scene, **row)
        p.span2 = 0.0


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

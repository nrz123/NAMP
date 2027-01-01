"""Matched, metered iterations of Flight203 and two multi-obstacle tasks."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight233_post import STARTS, Offset
from benchmarks.flight234 import Gust
from benchmarks.flight234_reference import shoot
from experiments import flight234, flight235
from experiments.flight203 import Limited
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS
from scenarios.flight_courses import GatesMixin, SlalomMixin


class TimedCheck(flight235.LimitByTime, Check):
    pass


class Gates(GatesMixin, Limited):
    pass


class Slalom(SlalomMixin, Limited):
    pass


DESIGNS = {
    "open": (Limited, 240101, tuple(TASKS)),
    "offset": (Offset, 241101, STARTS),
    "gust": (Gust, 241101, STARTS),
    "gates": (Gates, 242101, STARTS),
    "slalom": (Slalom, 243101, STARTS),
}
PLANNERS = ("R234", "R235", "R235-V", "R235-T")
ARMS = (*PLANNERS, "shoot", "rolling")
HOLDOUT = ("R235", "R235-V", "R235-T", "rolling")
BASE = "scene seed task arm step calls cpu cut event height distance action post_hit".split()
COSTS = "fine_calls face_calls continuous_calls review_calls".split()
DETAILS = (
    "fine05 coarse05 fine_goal coarse_goal coarse_graphs iterations witness_decisions "
    "measured_goal partial_controls refinement_calls"
).split()
EXTRA = (
    "screen_calls repair_calls screen_hits prefix refreshed proposed full no_hit "
    "tight large_error repairs repair_selected renewed prior_lost "
    "paired_scales directional_scales"
).split()
COLUMNS = [*BASE, *COSTS, *DETAILS, *EXTRA]


def planned(base, seed, task, scene, arm):
    cls = DESIGNS[scene][0]
    env = cls(seed, task)
    if arm == "R234":
        p = flight234.make(seed, env, Check)
    else:
        planner = TimedCheck if arm == "R235-T" else Check
        p = flight235.make(seed, env, planner, wider=arm in ("R235-V", "R235-T"))
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA)):
        row["post_hit"] = int(
            cls is not Limited and not row["cut"] and env.clearance(env.s) <= 0
        )
        yield dict(scene=scene, **row)


def run(root, parity, scenes, arms, holdout=False):
    preload()
    base = restore(root, 226101 + parity) if any(a in arms for a in PLANNERS) else None
    gc.collect()
    for scene in scenes:
        cls, start, tasks = DESIGNS[scene]
        if holdout:
            start += 6
        for seed in range(start + parity, start + 6, 2):
            for task in tasks:
                for arm in arms:
                    if arm == "shoot":
                        yield from shoot(scene, cls, seed, task)
                    elif arm == "rolling":
                        from benchmarks.flight235_reference import rolling

                        yield from rolling(scene, cls, seed, task)
                    else:
                        yield from planned(base, seed, task, scene, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    ap.add_argument("--scenes", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    ap.add_argument("--arms", choices=ARMS, nargs="+")
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    arms = args.arms or (HOLDOUT if args.holdout else ARMS)
    for row in run(args.root, args.parity, args.scenes, arms, args.holdout):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

"""R237. Fixed paired start states across three walls and both openings."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight236 import COLUMNS, planned
from experiments.flight203 import Limited
from experiments.hover181_warm import preload
from scenarios.flight237 import OPENINGS, wall

SEEDS = range(250101, 250117)
TASKS = ("forward", "still")
PLANNER = "R236-G"
REFERENCES = ("short2", "short4", "short6", "delay2", "delay4", "reserve", "pool")
ARMS = (PLANNER, *REFERENCES)


def designs():
    for course in OPENINGS:
        for sign in (-1, 1):
            cls = type("WallFlight", (wall(course, sign), Limited), {})
            yield f"{course}{sign:+d}", cls


def run(root, shard, arms):
    preload()
    base = restore(root, 226101 + shard % 2) if PLANNER in arms else None
    gc.collect()
    for scene, cls in designs():
        for seed in SEEDS[shard::4]:
            for task in TASKS:
                # Alternate within each shard, independently of checkpoint stream.
                order = (seed - SEEDS.start) // 4
                for arm in arms if order % 2 else arms[::-1]:
                    if arm == PLANNER:
                        yield from planned(base, scene, cls, seed, task, arm)
                    else:
                        from benchmarks.flight237_reference import control

                        yield from control(scene, cls, seed, task, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--shard", type=int, choices=range(4), required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.shard, args.arms):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

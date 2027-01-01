"""Matched policy tracking and flight references. Keep the two R223 streams isolated."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight233_post import STARTS, Offset, Post, direct
from benchmarks.flight233_summary import ROUTE
from experiments import flight233, flight234
from experiments.flight203 import Limited
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS


class Gust(Offset):
    """Same offset, start and normalized disturbance as Offset. Only execution changes."""

    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] *= 3.0


DESIGNS = {
    "center": (Post, 237101, STARTS),
    "offset": (Offset, 238101, STARTS),
    "open": (Limited, 239101, tuple(TASKS)),
    "gust": (Gust, 238101, STARTS),
}
ARMS = ("R233-D", "R234")
TRACKING = (
    "bend_selected",
    "feedback_saved",
    "turn_saved",
    "feedback_attempts",
    "corrected",
    "feedback_valid",
    "verified_choices",
    "blocked_switch",
    "safer",
    "faster",
    "paired_scales",
    "directional_scales",
    "aligned_turn",
    "opposed_turn",
)
BASE = "seed task arm step calls cpu cut event height distance action post_hit".split()
DETAILS = (
    "fine_calls face_calls continuous_calls review_calls review_reused fine05 coarse05 "
    "fine_goal coarse_goal coarse_graphs iterations witness_decisions measured_goal "
    "partial_controls refinement_calls"
).split()
COLUMNS = ["scene", *BASE, *DETAILS, *ROUTE, *TRACKING]


def planned(base, seed, task, scene, arm):
    cls = DESIGNS[scene][0]
    env = cls(seed, task)
    if arm == "R233-D":
        p = flight233.make(seed, env, Check, diverse=True)
    else:
        assert arm == "R234"
        p = flight234.make(seed, env, Check)
    for row in evaluate(p, base, arm, REPORT + ROUTE + TRACKING):
        row["post_hit"] = int(
            cls is not Limited and not row["cut"] and env.clearance(env.s) <= 0
        )
        yield row


def run(root, parity, scenes):
    preload()
    base = restore(root, 226101 + parity)
    gc.collect()
    for scene in scenes:
        cls, start, tasks = DESIGNS[scene]
        for seed in range(start + parity, start + 6, 2):
            for i, task in enumerate(tasks):
                for bend in (False, True) if cls is not Limited else (False,):
                    for row in direct(seed, task, cls, bend):
                        yield dict(scene=scene, **row)
                for arm in ARMS if (seed + i) % 2 == 0 else ARMS[::-1]:
                    for row in planned(base, seed, task, scene, arm):
                        yield dict(scene=scene, **row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    ap.add_argument("--scenes", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.parity, args.scenes):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

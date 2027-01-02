"""Fresh flights with matched starts, threefold wind stress and two rolling controls."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import COLUMNS as PRIOR
from benchmarks.flight235 import DESIGNS as ORIGINAL
from benchmarks.flight235 import EXTRA, Gates, TimedCheck
from benchmarks.flight235_reference import rolling
from experiments import flight235
from experiments.flight203 import Limited
from experiments.hover181_warm import preload


class WindGates(Gates):
    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] *= 3.0


DESIGNS = {s: (cls, start + 4000, tasks) for s, (cls, start, tasks) in ORIGINAL.items()}
DESIGNS["wind_gates"] = (WindGates, *DESIGNS["gates"][1:])
PLANNERS = ("R235-T", "R236", "R236-W", "R236-A", "R236-G")
CONFIRM = ("R235-T", "R236-A", "rolling", "reserve")
ARMS = (*PLANNERS[:-1], "rolling", "reserve")
GUARD = ("R235-T", "R236-A", "R236-G", "rolling", "reserve")
DIAGNOSTICS = (
    "early_choice late_replan bridge_choice approach_choice incomplete_choice "
    "route_probes bound_escape"
).split()
COLUMNS = [*PRIOR, *DIAGNOSTICS]


def planned(base, scene, cls, seed, task, arm):
    env = cls(seed, task)
    if arm == "R235-T":
        p = flight235.make(seed, env, TimedCheck, wider=True)
    else:
        from experiments import flight236

        p = flight236.make(
            seed,
            env,
            TimedCheck,
            widen_rates=arm == "R236-W",
            align_domain=arm == "R236-A",
            guarded=arm == "R236-G",
        )
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
        row["post_hit"] = int(
            cls is not Limited and not row["cut"] and env.clearance(env.s) <= 0
        )
        yield dict(scene=scene, **row)


def run(root, parity, scenes, arms, confirm=False, guard=False):
    preload()
    base = restore(root, 226101 + parity) if any(a in PLANNERS for a in arms) else None
    gc.collect()
    for scene in scenes:
        cls, start, tasks = DESIGNS[scene]
        if guard:
            start += 18
        elif confirm:
            start += 12
        for seed in range(start + parity, start + (6 if confirm or guard else 12), 2):
            for i, task in enumerate(tasks):
                for arm in arms if (seed + i) % 2 else arms[::-1]:
                    if arm == "rolling":
                        yield from rolling(scene, cls, seed, task)
                    elif arm == "reserve":
                        from benchmarks.flight236_reference import reserve

                        yield from reserve(scene, cls, seed, task)
                    else:
                        yield from planned(base, scene, cls, seed, task, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    ap.add_argument("--scenes", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    ap.add_argument("--arms", choices=(*PLANNERS, "rolling", "reserve"), nargs="+")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--confirm", action="store_true")
    group.add_argument("--guard", action="store_true")
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    arms = args.arms or (GUARD if args.guard else CONFIRM if args.confirm else ARMS)
    for row in run(args.root, args.parity, args.scenes, arms, args.confirm, args.guard):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

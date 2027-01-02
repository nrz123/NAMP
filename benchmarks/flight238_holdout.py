"""Fresh starts without either matching instrumentation or the second value bank."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA, TimedCheck
from benchmarks.flight236 import COLUMNS, DIAGNOSTICS
from benchmarks.flight237 import TASKS, designs
from experiments import flight236, flight238
from experiments.hover181_warm import preload

SEEDS = range(252101, 252109)
ARMS = ("R236-G", "R238")


class Exact(TimedCheck):
    def plan(self, **kwargs):
        d = super().plan(**kwargs)
        self.executed = d.action
        return d


def run(root, parity):
    preload()
    base = restore(root, 226101 + parity)
    gc.collect()
    for i, (scene, cls) in enumerate(designs()):
        for seed in SEEDS[parity::2]:
            for j, task in enumerate(TASKS):
                order = i + j + (seed - SEEDS.start) // 2
                for arm in ARMS if order % 2 else ARMS[::-1]:
                    env = cls(seed, task)
                    p = (
                        flight238.fast(seed, env, Exact)
                        if arm == "R238"
                        else flight236.make(seed, env, Exact, guarded=True)
                    )
                    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
                        if not row["cut"]:
                            row["action"] = " ".join(str(float(x)) for x in p.executed)
                        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
                        yield dict(scene=scene, **row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.parity):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

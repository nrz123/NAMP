"""Repeat every cut start in all three arms. Never replace the primary results."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight238 import ARMS, COLUMNS, SEEDS, courses, flight
from experiments.hover181_warm import preload


def cases(folder):
    with (folder / "episodes.csv").open(newline="") as fp:
        return sorted(
            {
                (r["scene"], int(r["seed"]), r["task"])
                for r in csv.DictReader(fp)
                if r["outcome"] in ("cpu", "calls")
            }
        )


def repeat(root, folder):
    preload()
    cls = dict(courses())
    targets = cases(folder)
    for parity in (0, 1):
        wanted = [k for k in targets if (k[1] - SEEDS.start) % 2 == parity]
        if not wanted:
            continue
        base = restore(root, 226101 + parity)
        gc.collect()
        for i, (scene, seed, task) in enumerate(wanted):
            for arm in ARMS[i % 3 :] + ARMS[: i % 3]:
                yield from flight(base, scene, cls[scene], seed, task, arm)
        del base
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("primary", type=Path)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in repeat(args.root, args.primary):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

"""Joint single-core repeat of R251 and CEM with the shared mean forecast."""

import argparse
import csv
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight249_serial import check, rerun
from benchmarks.flight251 import flight
from benchmarks.flight251_cem import ARMS, rollout
from benchmarks.flight251_serial import subset

GROUP = ("R251", *ARMS)


def joint(parity):
    for i, (name, cls, seed, task, _) in enumerate(subset(parity)):
        j = i % len(GROUP)
        order = GROUP[j:] + GROUP[:j]
        yield name, cls, seed, task, order if i % 2 else order[::-1]


def dispatch(base, name, cls, seed, task, arm):
    simulate = flight if arm == "R251" else rollout
    yield from simulate(base, name, cls, seed, task, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("drift", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.folder, design=joint, rollout=dispatch)
    rows = check(
        args.source, args.folder, design=joint, arms=GROUP, expected=40, extra_source=args.drift
    )
    path = args.folder / "comparison.csv"
    if args.root:
        write(path, rows)
    else:
        with path.open(newline="") as fp:
            assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in r.items()} for r in rows]

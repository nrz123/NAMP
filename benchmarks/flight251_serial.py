"""Verify the same histories on one pinned CPU for the first two seeds per stratum."""

import argparse
import csv
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight249_serial import check, rerun
from benchmarks.flight251 import ARMS, SCOPES, cases, flight


def subset(parity):
    seeds = {s for _, ids in SCOPES for s in ids[:2]}
    for shard in range(parity, 8, 2):
        for case in cases(shard):
            if case[2] in seeds:
                yield case


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.folder, design=subset, rollout=flight)
    rows = check(args.source, args.folder, design=subset, arms=ARMS, expected=40)
    path = args.folder / "comparison.csv"
    if args.root:
        write(path, rows)
    else:
        with path.open(newline="") as fp:
            assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in r.items()} for r in rows]

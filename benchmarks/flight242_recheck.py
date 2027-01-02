"""Repeat the entire matched block for every interrupted R242 task."""

import argparse
from pathlib import Path

from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases, run
from benchmarks.flight242 import ARMS, COLUMNS, flight
from benchmarks.flight242_summary import analyze, same_history


def review(primary, folder, out):
    keys = cases(primary)
    if not keys:
        return
    groups = trials(folder.glob("retry*.csv"), COLUMNS)
    for k, seq in groups.items():
        for a, b in zip(primary[k], seq):
            if a["cut"] or b["cut"]:
                break
            same_history(a, b)
    analyze(groups, keys, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    data = trials(args.primary.glob("*.csv"), COLUMNS)
    if args.review:
        review(data, args.folder, args.review)
    elif args.root and args.parity is not None:
        run(args.root, cases(data), args.folder, args.parity, arms=ARMS, rollout=flight)
    else:
        ap.error("pass --review or both --root and --parity")

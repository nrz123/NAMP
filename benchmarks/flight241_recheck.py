"""Repeat all R241 arms at cut starts. Keep both sets of results."""

import argparse
from pathlib import Path

from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases, review, run
from benchmarks.flight241 import ARMS, COLUMNS, flight
from benchmarks.flight241_summary import analyze

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    primary = trials(args.primary.glob("*.csv"), COLUMNS)
    if args.review:
        review(primary, args.output, args.review, audit=analyze)
    elif args.root and args.parity is not None:
        run(args.root, cases(primary), args.output, args.parity, arms=ARMS, rollout=flight)
    else:
        ap.error("pass --review or both --root and --parity")

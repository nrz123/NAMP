"""Matched R230 / R233 trials with a separate replay of the R232 guarded starts."""

import argparse
from pathlib import Path

from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, compare, evaluate
from benchmarks.flight233_summary import ARMS, ROUTE, SEEDS
from experiments import flight230, flight233


def flight(base, seed, task, arm):
    p = {"R230": flight230, "R233": flight233}[arm].make(seed, task, Check)
    yield from evaluate(p, base, arm, REPORT + ROUTE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--previous", choices=("a", "b"))
    args = ap.parse_args()
    compare(args.root, args.seed, args.previous, flight, SEEDS, ARMS, 233101)

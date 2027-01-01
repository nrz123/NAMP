"""Paired physical-time study and a separate replay on the R230 seeds."""

import argparse
from pathlib import Path

from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, compare, evaluate
from benchmarks.flight231_summary import ARMS, CLOCK, SEEDS
from experiments import flight230, flight231


def flight(base, seed, task, arm):
    api = {"R230": flight230, "R231": flight231}[arm]
    p = api.make(seed, task, Check)
    for row in evaluate(p, base, arm, REPORT + CLOCK):
        if not row["cut"]:
            assert not row["coarse_overlap_root"]
            assert row["clock_calls"] <= row["clock_extensions"] <= 12
            assert row["long_passages"] <= row["timed_passages"]
            assert row["slow_rows"] <= row["variable_rows"] <= row["clock_rows"]
            assert row["clock_calls"] <= row["face_calls"]
        yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--previous", choices=("a", "b"), help="R231 on the R230 cases")
    args = ap.parse_args()
    compare(args.root, args.seed, args.previous, flight, SEEDS, ARMS, 230101)

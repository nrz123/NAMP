"""Fresh R230 versus R232, plus R232 on the earlier R231 diagnostic cases."""

import argparse
from pathlib import Path

from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, compare, evaluate
from benchmarks.flight231_summary import CLOCK
from benchmarks.flight232_summary import ARMS, FIT, GUARDED, SEEDS
from experiments import flight230, flight232


def flight(base, seed, task, arm):
    if arm == "R230":
        p = flight230.make(seed, task, Check)
    else:
        p = flight232.make(seed, task, Check, guarded=arm == "R232-guarded")
    for row in evaluate(p, base, arm, REPORT + CLOCK + FIT):
        if not row["cut"]:
            assert not row["coarse_overlap_root"]
            assert row["pilot_replayed"] <= row["pilot_calls"] <= min(36, row["review_calls"])
            assert row["fit_chosen"] <= row["fit_controls"] <= 4
            assert row["clock_calls"] <= row["clock_extensions"] <= 12
        yield row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "--guarded",
        action="store_true",
        help="compare the conservative variant on a new set of starts",
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=(*SEEDS, *GUARDED))
    group.add_argument("--previous", choices=("a", "b"), help="R232 on the R231 cases")
    args = ap.parse_args()
    seeds = GUARDED if args.guarded else SEEDS
    if args.seed is not None and args.seed not in seeds:
        ap.error("seed outside this comparison")
    arms = ("R230", "R232-guarded") if args.guarded else ARMS
    compare(args.root, args.seed, args.previous, flight, seeds, arms, seeds.start - 1000)

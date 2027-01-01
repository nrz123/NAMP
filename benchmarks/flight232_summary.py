"""Validate the pilot costs and summarize the R232 runs."""

import csv
import sys
from pathlib import Path

from benchmarks.flight230_summary import TOTALS, summarize
from benchmarks.flight231_summary import CLOCK, checked

SEEDS = range(232101, 232107)
GUARDED = range(233101, 233107)
ARMS = ("R230", "R232")
FIT = ("pilot_calls", "pilot_replayed", "fit_controls", "fit_chosen", "margin_changes")


def verified(rows):
    for row in checked(rows):
        counts = {k: int(row[k]) for k in FIT}
        assert min(counts.values()) >= 0
        if row["arm"] == "R230":
            assert not any(counts.values())
        assert (
            counts["pilot_replayed"]
            <= counts["pilot_calls"]
            <= min(36, int(row["review_calls"]))
        )
        assert (
            counts["fit_chosen"]
            <= counts["fit_controls"]
            <= min(4, int(row["partial_controls"]))
        )
        assert counts["fit_chosen"] <= int(row["partial_chosen"]) <= 1
        assert counts["margin_changes"] <= int(row["witness_decisions"]) <= 1
        yield row


def episodes(path, previous=False, *, guarded=False):
    seeds = GUARDED if guarded else SEEDS
    arms = ("R230", "R232-guarded") if guarded else ARMS
    with Path(path).open(newline="") as file:
        yield from summarize(
            verified(csv.DictReader(file)),
            previous,
            seeds=range(seeds.start - 1000, seeds.stop - 1000) if previous else seeds,
            arms=arms[1:] if previous else arms,
            totals=TOTALS + CLOCK + FIT,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("decisions")
    parser.add_argument("previous", nargs="?")
    args = parser.parse_args()
    flights = list(episodes(args.decisions, guarded=args.guarded))
    if args.previous:
        flights.extend(episodes(args.previous, previous=True, guarded=args.guarded))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(flights[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flights)

"""Validate paired trials and previous-seed replay independently, without MuJoCo."""

import csv
import sys
from pathlib import Path

from benchmarks.flight230_summary import TOTALS, summarize

ARMS = ("R230", "R231")
SEEDS = range(231101, 231107)
CLOCK = (
    "clock_calls",
    "clock_extensions",
    "extended_exits",
    "timed_passages",
    "long_passages",
    "clock_rows",
    "variable_rows",
    "mixed_rows",
    "slow_rows",
    "peak_selected",
    "peak_changes",
)


def checked(rows):
    for row in rows:
        counts = {k: int(row[k]) for k in CLOCK}
        assert min(counts.values()) >= 0
        if row["arm"] == "R230":
            assert not any(counts.values())
        assert counts["clock_calls"] <= counts["clock_extensions"] <= 12
        assert counts["clock_calls"] <= int(row["face_calls"])
        assert counts["extended_exits"] <= counts["clock_extensions"]
        assert counts["long_passages"] <= counts["timed_passages"]
        assert counts["slow_rows"] <= counts["variable_rows"] <= counts["clock_rows"]
        assert counts["mixed_rows"] <= counts["variable_rows"]
        assert max(counts["peak_changes"], counts["peak_selected"]) <= 1
        yield row


def episodes(path, previous=False):
    with Path(path).open(newline="") as file:
        yield from summarize(
            checked(csv.DictReader(file)),
            previous,
            seeds=range(230101, 230107) if previous else SEEDS,
            arms=("R231",) if previous else ARMS,
            totals=TOTALS + CLOCK,
        )


if __name__ == "__main__":
    flights = list(episodes(sys.argv[1]))
    if len(sys.argv) > 2:
        flights.extend(episodes(sys.argv[2], previous=True))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(flights[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flights)

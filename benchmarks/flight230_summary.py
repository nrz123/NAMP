"""Check the R230 decision ledger and produce one outcome per attempted flight."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.flight229_summary import TASKS

ARMS = ("R229-light", "R230")
SEEDS = range(230101, 230107)
TOTALS = (
    "calls",
    "face_calls",
    "fine_calls",
    "continuous_calls",
    "review_calls",
    "review_reused",
    "partial_controls",
    "entry_draws",
    "known_exits",
    "entry_up",
    "entry_down",
)


def check(row):
    new = row["arm"] in ("R230", "R231", "R232", "R232-guarded", "R233")
    assert row["cut"] in ("", "cpu", "calls")
    assert int(row["calls"]) <= 8000 and int(row["span_stops"]) == 0
    assert int(row["interface_hits"]) <= int(row["interface_draws"])
    if row["cut"]:
        assert not row["event"] and not row["action"]
        return
    assert float(row["cpu"]) <= 3.0
    assert not int(row["fine_overlap_root"])
    assert not new or not int(row["coarse_overlap_root"])
    assert int(row["refinement_calls"]) <= 32
    assert int(row["known_exits"]) <= int(row["entry_draws"])
    assert int(row["partial_controls"]) <= (10 if new else 0)
    assert int(row["review_calls"]) + int(row["review_reused"]) <= (112 if new else 54)
    assert int(row["calls"]) == 57 * (row["step"] == "1") + sum(
        int(row[k]) for k in TOTALS[1:5]
    )
    assert 0 <= int(row["chosen_measured_goal"]) <= int(row["measured_goal"]) <= 1
    control = [float(x) for x in row["action"].split()]
    assert len(control) == 4 and max(map(abs, control)) <= 1.0
    if row["event"] == "1":
        assert float(row["distance"]) <= 0.450001 and abs(float(row["height"])) < 1


def summarize(rows, previous=False, *, seeds=None, arms=None, totals=TOTALS):
    groups = defaultdict(list)
    for row in rows:
        check(row)
        groups[int(row["seed"]), row["task"], row["arm"]].append(row)
    if seeds is None:
        seeds = range(229101, 229107) if previous else SEEDS
    if arms is None:
        arms = ("R230",) if previous else ARMS
    assert set(groups) == {(s, t, a) for s in seeds for t in TASKS for a in arms}
    for (seed, task, arm), seq in sorted(groups.items()):
        seq.sort(key=lambda r: int(r["step"]))
        assert [int(r["step"]) for r in seq] == list(range(1, len(seq) + 1))
        assert all(r["event"] == "0" and not r["cut"] for r in seq[:-1])
        end = seq[-1]
        assert len(seq) <= 16 and (end["cut"] or end["event"] != "0" or len(seq) == 16)
        outcome = end["cut"] or {"1": "success", "-1": "failure", "0": "limit"}[end["event"]]
        done = [r for r in seq if not r["cut"]]
        yield dict(
            group="previous" if previous else "fresh",
            seed=seed,
            task=task,
            arm=arm,
            result=outcome,
            attempts=len(seq),
            executed=len(done),
            cpu=round(sum(float(r["cpu"]) for r in seq), 6),
            height_exit=int(outcome == "failure" and abs(float(end["height"])) >= 1),
            closest_executed=min((float(r["distance"]) for r in done), default=""),
            **{k: sum(int(r[k]) for r in seq) for k in totals},
            **{
                k: sum(int(r[k]) > 0 for r in done)
                for k in (
                    "partial_chosen",
                    "stopped_chosen",
                    "measured_goal",
                    "witness_decisions",
                    "coarse_goal",
                    "fine_goal",
                    "coarse_overlap_root",
                    "review_changes",
                )
            },
        )


if __name__ == "__main__":
    with Path(sys.argv[1]).open(newline="") as file:
        flights = list(summarize(csv.DictReader(file)))
    if len(sys.argv) > 2:
        with Path(sys.argv[2]).open(newline="") as file:
            flights.extend(summarize(csv.DictReader(file), previous=True))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(flights[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(flights)

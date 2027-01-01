"""Verify the paired decision ledgers and emit one row per closed-loop flight."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

TASKS = ("near", "middle", "forward", "still", "cross", "reverse", "farther")
GROUPS = {
    "screen": range(226101, 226107),
    "recheck": (226107, 226108),
    "fresh": range(229101, 229107),
}
COUNTS = (
    "calls",
    "face_calls",
    "refinement_calls",
    "review_calls",
    "review_changes",
    "witness_decisions",
    "measured_goal",
    "avoided_failure",
    "no_safe_control",
)


def check(row):
    arm = row["arm"]
    assert row["cut"] in ("", "cpu", "calls")
    assert int(row["calls"]) <= 8000 and int(row["span_stops"]) == 0
    assert int(row["refinement_calls"]) <= {"R228": 0, "R229": 192, "light": 32}[arm]
    assert int(row["review_calls"]) <= {"R228": 0, "R229": 90, "light": 54}[arm]
    assert int(row["interface_hits"]) <= int(row["interface_draws"])
    if row["cut"]:
        assert not row["event"]
        return
    assert float(row["cpu"]) <= 3.0
    costs = ("fine_calls", "continuous_calls", "face_calls", "review_calls")
    assert int(row["calls"]) == 57 * (row["step"] == "1") + sum(int(row[k]) for k in costs)
    assert 0 <= int(row["chosen_measured_goal"]) <= int(row["measured_goal"]) <= 1
    assert arm == "R228" or int(row["fine_overlap_root"]) == 0


def episodes(root):
    for group, seeds in GROUPS.items():
        data = defaultdict(list)
        arms = ("R228", "R229", "light")
        for name in (group, f"light_{group}"):
            with (root / f"{name}.csv").open(newline="") as file:
                for row in csv.DictReader(file):
                    check(row)
                    assert (row["arm"] == "light") == name.startswith("light_")
                    data[int(row["seed"]), row["task"], row["arm"]].append(row)
        assert set(data) == {(s, t, a) for s in seeds for t in TASKS for a in arms}
        for (seed, task, arm), rows in sorted(data.items()):
            rows.sort(key=lambda r: int(r["step"]))
            assert [int(r["step"]) for r in rows] == list(range(1, len(rows) + 1))
            if group == "screen":
                assert len(rows) == 1
                continue
            assert all(not r["cut"] and r["event"] == "0" for r in rows[:-1])
            end = rows[-1]
            assert len(rows) <= 16 and (end["cut"] or end["event"] != "0" or len(rows) == 16)
            result = end["cut"] or {"1": "success", "-1": "failure", "0": "limit"}[end["event"]]
            yield dict(
                group=group,
                seed=seed,
                task=task,
                arm=arm,
                decisions=len(rows),
                executed=len(rows) - int(bool(end["cut"])),
                result=result,
                cpu=round(sum(float(r["cpu"]) for r in rows), 6),
                height_exit=int(result == "failure" and abs(float(end["height"])) >= 1),
                **{k: sum(int(r[k]) for r in rows) for k in COUNTS},
            )


if __name__ == "__main__":
    result = list(episodes(Path(sys.argv[1])))
    out = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(result)

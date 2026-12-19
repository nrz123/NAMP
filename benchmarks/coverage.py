"""核对已存轨迹、每次方向选择的截窗统计与四组续训摘要。"""

import csv
import gzip
import json
import sys
from collections import Counter

import numpy as np

from benchmarks.navigation import check_episode, guide, load, steps
from experiments.coverage import ARMS, move_window
from experiments.navigation import ARCHIVE, TASKS
from namp.training import _digest

ROOT = ARCHIVE.parent / "navigation133"


def read(name):
    with gzip.open(ROOT / f"{name}.json.gz") as f:
        return json.load(f)


def possible(case, roll_scale):
    # 已知航点的独立跟踪器仅用于检查可行性，轨迹与参数都不进入 NAMP。
    env = TASKS["drone"](case)
    while not env.event(env.s) and env.steps < env.limit:
        u = guide(env)
        u[0] *= roll_scale
        env.step(u)
    return env.event(env.s) == 1


def summary(records, group, width):
    decisions = [d for r in records for d in r["decisions"]]
    results = []
    for level in (0, 1):
        calls = [d["calls"][level] for d in decisions]
        for c in calls:
            assert c["level"] == level
            assert 0 <= c["visible"] <= c["points"]
            assert 0 <= c["kept"] <= c["mass"] + 1e-10
            assert (c["nearest"] is None) == (c["points"] == 0)
            if c["points"]:
                assert (c["nearest"] <= width // 2) == bool(c["visible"])
        empty = [c for c in calls if not c["points"]]
        clipped = sum(c["points"] > 0 and not c["visible"] for c in calls)
        mass = sum(c["mass"] for c in calls)
        kept = sum(c["kept"] for c in calls)
        results.append(
            dict(
                group=group,
                level=level + 1,
                decisions=len(calls),
                root_only=len(empty) + clipped,
                no_successor=len(empty),
                all_fail=sum(c["fail"] == 1 for c in empty),
                outside_only=clipped,
                retained_pct=round(100 * kept / mass, 2) if mass else None,
                median_depth=float(np.median([c["depth"] for c in calls])),
                max_depth=max(c["depth"] for c in calls),
                episodes_with_goal_sample=sum(
                    r["decisions"][-1]["anchors_seen"] > 0 for r in records
                ),
                steps_using_goal=sum(d["anchors_used"] > 0 for d in decisions),
            )
        )
    return results


def check_arm(arm, width):
    records = read(f"{arm}_episodes")
    initial = load("drone")
    move_window(initial, width)
    previous = _digest(initial)
    assert [r["case"] for r in records] == list(range(132009, 132017))
    for row in records:
        assert row["arm"] == arm and row["task"] == "drone"
        check_episode(row)
        assert len(row["decisions"]) == row["steps"]
        info = row["training"]
        assert info["loaded"] and info["before"]["state_sha256"] == previous
        assert info["after"]["visits"] - info["before"]["visits"] == 2 * row["steps"]
        previous = info["after"]["state_sha256"]
    assert _digest(read(arm)) == previous
    return records


def performance(records):
    actions = [s for r in records for s in steps(r)]
    gates = Counter(s["state"][0] for s in actions if s["event"] >= 0)
    return dict(
        first=gates[2.5],
        second=gates[5.5],
        third=gates[8.5],
        successes=sum(r["event"] == 1 for r in records),
        calls_per_step=round(sum(r["calls"] for r in records) / len(actions), 2),
        c_updates=records[-1]["training"]["after"]["c_updates"],
        visits=records[-1]["training"]["after"]["visits"],
    )


def audit():
    rows = []
    for task in TASKS:
        records = read(f"{task}_trace")
        ref = {
            r["case"]: r for r in load("episodes") if r["arm"] == "full" and r["task"] == task
        }
        assert [r["case"] for r in records] == sorted(ref)
        assert all(len(r["decisions"]) == ref[r["case"]]["steps"] for r in records)
        rows.extend(summary(records, task, 9))
    for case in range(132009, 132017):
        assert possible(case, 0.95)
    for arm, (width, _) in ARMS.items():
        records = check_arm(arm, width)
        metrics = performance(records)
        for row in summary(records, arm, width):
            rows.append({**row, **metrics})
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[-1].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    audit()

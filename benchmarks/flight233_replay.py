"""Audit paired reference and transfer trajectories, including unexecuted cuts."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_post import SEEDS, STARTS, Offset, Post
from experiments.flight203 import Limited
from scenarios.flight203 import TASKS
from scenarios.flight_guidance import FlightGuidance

DESIGNS = {
    "previous": (Limited, range(233101, 233107), TASKS, ("direct",)),
    "open": (Limited, range(234101, 234107), TASKS, ("direct", "R233-D")),
    "center": (Post, SEEDS, STARTS, ("direct", "bend", "R230", "R233", "R233-D")),
    "offset": (Offset, range(236101, 236107), STARTS, ("direct", "bend", "R230", "R233-D")),
}


def replay(cls, seed, task, arm, rows):
    env = cls(seed, task)
    error = 0.0
    assert 0 < len(rows) <= env.limit
    for i, row in enumerate(rows, 1):
        assert int(row["step"]) == i
        assert 0 <= int(row["calls"]) <= 8000
        if arm in ("direct", "bend"):
            assert int(row["calls"]) == 0 and not row["cut"]
        if row["cut"]:
            assert i == len(rows) and row["cut"] in ("calls", "cpu")
            assert not any(row[k] for k in ("event", "action", "distance", "height"))
            return row["cut"], error
        assert 0 <= float(row["cpu"]) <= 3.0
        u = tuple(map(float, row["action"].split()))
        assert len(u) == 4 and all(abs(v) <= 1 for v in u)
        env.step(u)
        event = env.event(env.s)
        blocked = cls is not Limited and env.clearance(env.s) <= 0
        assert int(row["post_hit"]) == int(blocked)
        assert int(row["event"]) == event and (not event or i == len(rows))
        error = max(
            error,
            abs(float(row["height"]) - env.s[2]),
            abs(float(row["distance"]) - np.linalg.norm(env.s[:3] - env.goal)),
        )
        assert error < 1e-4
    assert event or env.steps == env.limit
    if event < 0:
        return ("post" if blocked else "boundary"), error
    return ("success" if event else "limit"), error


def fixed_turn(cls, seed, task, first):
    """Offline only. Keep the initial turn for a quarter of the flight, then home."""
    if first["cut"]:
        return None
    env = cls(seed, task)
    guidance = FlightGuidance(env)
    chosen = tuple(map(float, first["action"].split()))
    # Compare at exactly the precision of the archived controls.
    matches = []
    for side in (-1, 1):
        u = guidance.control(env.s, env.limit, side)
        if tuple(float(f"{v:g}") for v in u) == chosen:
            matches.append(side)
    if len(matches) != 1:
        return None
    while env.steps < env.limit:
        side = matches[0] if 4 * env.steps < env.limit else 0
        env.step(guidance.control(env.s, env.limit - env.steps, side))
        if env.event(env.s):
            break
    return env.event(env.s) == 1


def audit(files):
    trials = defaultdict(list)
    for file in files:
        with Path(file).open(newline="") as fp:
            for r in csv.DictReader(fp):
                trials[int(r["seed"]), r["task"], r["arm"]].append(r)
    ordered = []
    for label, (cls, seeds, tasks, arms) in DESIGNS.items():
        for arm in arms:
            counts = Counter()
            turns = Counter()
            error = cpu = 0.0
            calls = attempts = 0
            for seed in seeds:
                for task in tasks:
                    seq = sorted(trials.pop((seed, task, arm)), key=lambda r: int(r["step"]))
                    result, diff = replay(cls, seed, task, arm, seq)
                    counts[result] += 1
                    if cls is not Limited and arm == "R233-D":
                        fixed = fixed_turn(cls, seed, task, seq[0])
                        if fixed is not None:
                            turns[result, fixed] += 1
                    error = max(error, diff)
                    calls += sum(int(r["calls"]) for r in seq)
                    cpu += sum(float(r["cpu"]) for r in seq)
                    attempts += len(seq)
                    ordered.extend(seq)
            print(
                label,
                arm,
                dict(counts),
                "attempts",
                attempts,
                "calls",
                calls,
                "cpu",
                round(cpu, 5),
                "max_error",
                format(error, ".3g"),
                file=sys.stderr,
            )
            if turns:
                print(
                    label,
                    "matching first turn (R233-D result, fixed turn success)",
                    dict(turns),
                    file=sys.stderr,
                )
    assert not trials, list(trials)[:5]
    return ordered


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--merge", action="store_true", help="write verified rows to stdout")
    args = ap.parse_args()
    rows = audit(args.paths)
    if args.merge:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

"""Offline Flight203 audit of logged controls. Never used by a planner."""

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scenarios.flight203 import Flight


def replay(sequence):
    first = sequence[0]
    env = Flight(int(first["seed"]), first["task"])
    error = 0.0
    plane = False
    for step, record in enumerate(sequence, 1):
        assert int(record["step"]) == step
        if record["cut"]:
            return record["cut"], error
        action = tuple(map(float, record["action"].split()))
        env.step(action)
        assert env.event(env.s) == int(record["event"])
        xyz = env.s[:3]
        delta = xyz - env.goal
        dist = float(np.linalg.norm(delta))
        plane |= bool(delta @ env.goal >= 0)
        error = max(
            error, abs(dist - float(record["distance"])), abs(xyz[2] - float(record["height"]))
        )
    assert error < 1e-4, ("replay discrepancy", error)
    if env.event(env.s) > 0:
        outcome = "success"
    elif env.event(env.s) < 0:
        xyz, rot = env.s[:3], env.s[3:6]
        causes = {
            "radius": np.linalg.norm(xyz[:2]) >= env.boundary_radius,
            "height": abs(xyz[2]) >= 1,
            "tilt": np.linalg.norm(rot[:2]) >= 0.75,
            "yaw": abs(rot[2]) >= 1,
        }
        outcome = "+".join(k for k in causes if causes[k])
        assert outcome
    else:
        assert env.steps == env.limit
        outcome = "limit_beyond_plane" if plane else "limit_before_plane"
    return outcome, error


def audit(file):
    trials = defaultdict(list)
    with Path(file).open(newline="") as fp:
        for r in csv.DictReader(fp):
            trials[r["arm"], r["seed"], r["task"]].append(r)
    counts = defaultdict(Counter)
    largest = defaultdict(float)
    for (arm, _, _), seq in sorted(trials.items()):
        outcome, error = replay(sorted(seq, key=lambda r: int(r["step"])))
        counts[arm][outcome] += 1
        largest[arm] = max(largest[arm], error)
    for arm, result in counts.items():
        print(file, arm, dict(result), "max_error", format(largest[arm], ".3g"))


if __name__ == "__main__":
    for file in sys.argv[1:]:
        audit(file)

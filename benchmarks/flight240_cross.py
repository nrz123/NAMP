"""Score both closed-loop paths against both preselected targets at a common state."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import COLUMNS
from benchmarks.flight240_summary import action, read


def path(cls, seed, task, seq):
    env = cls(seed, task)
    states = [env.s.copy()]
    for r in seq:
        if r["cut"]:
            break
        env.step(action(r))
        if env.event(env.s) < 0:
            break
        states.append(env.s.copy())
    return np.asarray(states)


def touch(x, box):
    lo, hi = np.asarray(box)
    matches = ((x >= lo) & (x < hi)).reshape(len(x), 4, 3).all(axis=2)
    pos, attitude, velocity, rates = matches.T
    valid = pos.copy()
    valid[:2] = False
    return dict(
        pos=int(valid.any() and not pos[:2].any()),
        with_attitude=int((valid & attitude).any()),
        with_velocity=int((valid & velocity).any()),
        with_rates=int((valid & rates).any()),
        joint=int(
            (valid & attitude & velocity & rates).any() and not matches[:2].all(axis=1).any()
        ),
    )


def cross(root):
    groups = trials((root / "traces").glob("*.csv"), COLUMNS)
    designs = dict(courses())
    cache = {}
    with (root / "matched.csv").open(newline="") as fp:
        for record in csv.DictReader(fp):
            scene, seed, task = record["scene"], int(record["seed"]), record["task"]
            k = int(record["step"]) - 1
            targets = {}
            states = {}
            for name, col in (("g", "reference"), ("v", "comparison")):
                key = scene, seed, task, record[col]
                seq = groups[key]
                if key not in cache:
                    cache[key] = path(designs[scene], seed, task, seq)
                states[name] = cache[key]
                targets[name] = read(seq[k])["target"]
                record[name + "_cut"] = int(bool(seq[-1]["cut"]))
            np.testing.assert_array_equal(states["g"][: k + 1], states["v"][: k + 1])
            for policy, x in states.items():
                for label, box in targets.items():
                    for field, value in touch(x[k + 1 :], box).items():
                        record[policy + "_to_" + label + "_" + field] = value
            yield record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    write(args.output, list(cross(args.folder)))

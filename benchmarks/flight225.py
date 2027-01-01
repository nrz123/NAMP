"""Reproduce the paired Flight203 call audit. Supply the extracted R223 archive."""

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np

from benchmarks.flight224 import Audit, check, restore
from experiments import flight224, flight225
from experiments.flight207_shadow import PrivateNodes
from experiments.hover181_warm import preload
from namp.oracle_reuse import Expansion
from scenarios.flight203 import TASKS

ARMS = {
    "R224": None,
    "reuse": Expansion(),
    "coarse": Expansion(face_floor=0.001),
    "both": Expansion(face_floor=0.001, fine_floor=0.001),
}
KEYS = (
    "fine_calls",
    "face_calls",
    "continuous_calls",
    "translated_predictions",
    "calibration_hits",
    "fine_skips",
    "face_skips",
    "deferred_face_draws",
)


class Record(Audit):
    def _choose_action(self, *args):
        self.result = super()._choose_action(*args)
        return self.result


def controller(seed, task, base, arm):
    policy = ARMS[arm]
    if policy is None:
        p = flight224.make(seed, task, Record)
    else:
        p = flight225.make(seed, task, Record, expansion=policy)
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    return p


def decision(p, arm):
    previous = p.metrics.copy()
    row = check(p)
    stats = p.metrics - previous
    row.update(arm=arm, cpu=round(row["cpu"], 6))
    row.update({name: stats[name] for name in KEYS})
    row["cold"] = 57 if row["step"] == 1 else 0
    assert row["cut"] or row["calls"] == (
        row["cold"] + row["fine_calls"] + row["face_calls"] + row["continuous_calls"]
    )
    if not row["cut"]:
        e = p.boundary.env
        row.update(event=e.event(e.s), action=" ".join(f"{z:g}" for z in p.result.action))
    return row


def compare(first, other):
    a, b = first.result, other.result
    return (
        a.action == b.action
        and a.passes == b.passes
        and a.candidates == b.candidates
        and len(a.credits) == len(b.credits)
        and all(
            np.array_equal(u.matrix.toarray(), v.matrix.toarray())
            and np.array_equal(u.direction, v.direction)
            for u, v in zip(a.credits, b.credits, strict=True)
        )
        and np.array_equal(first.boundary.env.s, other.boundary.env.s)
    )


def cases(base, seed, task):
    old = controller(seed, task, base, "R224")
    new = controller(seed, task, base, "reuse")
    # Repeat the R224 near checks and run four complete paired trajectories
    # on fresh seeds. Threshold treatments compare only identical first states.
    steps = 1
    if seed in (224101, 224102) and task == "near":
        steps = 3
    if seed in (225101, 225102) and task in ("near", "forward"):
        steps = old.boundary.env.limit
    for step in range(steps):
        pair = [("R224", old), ("reuse", new)]
        if (seed + step + list(TASKS).index(task)) % 2:
            pair.reverse()
        records = {name: decision(p, name) for name, p in pair}
        a, b = records["R224"], records["reuse"]
        if not (a["cut"] or b["cut"]):
            b["same_action"] = int(old.result.action == new.result.action)
            b["same_search"] = int(compare(old, new))
            assert b["same_search"] and a["calls"] == (
                b["calls"] + b["translated_predictions"] + b["calibration_hits"]
            )
            for key in ("tested", "contacts", "budget_skips", "max_fine05", "max_coarse05"):
                assert a[key] == b[key]
        yield a
        yield b
        if not step:
            for name in ("coarse", "both"):
                p = controller(seed, task, base, name)
                row = decision(p, name)
                if not (row["cut"] or a["cut"]):
                    row["same_action"] = int(old.result.action == p.result.action)
                    row["same_search"] = int(compare(old, p))
                yield row
        if a["cut"] or b["cut"] or a["event"] or b["event"]:
            break


def main(root):
    preload()
    writer = csv.DictWriter(
        sys.stdout,
        lineterminator="\n",
        fieldnames=[
            "seed",
            "task",
            "step",
            "arm",
            "calls",
            "cpu",
            "cut",
            "cold",
            *KEYS,
            "first_fine05",
            "max_fine05",
            "max_coarse05",
            "fine_depth",
            "coarse_depth",
            "tested",
            "contacts",
            "budget_skips",
            "values",
            "action",
            "same_action",
            "same_search",
            "event",
        ],
    )
    writer.writeheader()
    for start in (224101, 224102):
        base = restore(root, start)
        gc.collect()
        for seed in (start, start + 1000, start + 1002):
            for task in TASKS:
                for row in cases(base, seed, task):
                    writer.writerow(row)
                    sys.stdout.flush()
        del base
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)

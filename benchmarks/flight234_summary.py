"""Validate all paired starts, replay actual controls and report route switches."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_post import Offset
from benchmarks.flight233_replay import replay
from benchmarks.flight234 import ARMS, COLUMNS, DESIGNS, DETAILS, ROUTE, TRACKING
from benchmarks.flight234_reference import shoot
from experiments.flight203 import Limited

METRICS = (*DETAILS, *ROUTE, *TRACKING)


def check_plan(arm, rows):
    saved = feedback = 0
    for step, r in enumerate(rows, 1):
        if r["cut"]:
            continue
        x = {k: int(v) for k, v in r.items() if k in METRICS}
        assert min(x.values()) >= 0
        assert int(r["calls"]) == 57 * (step == 1) + sum(
            x[k + "_calls"] for k in ("fine", "face", "continuous", "review")
        )
        assert x["partial_controls"] <= 10 and x["refinement_calls"] <= 32
        assert x["review_calls"] + x["review_reused"] <= 112
        assert x["fine05"] <= 24 and x["coarse05"] <= 24 and x["iterations"] > 0
        assert x["local_graphs"] <= x["coarse_graphs"]
        assert not x["local_graphs"] or x["suffix_valid"]
        assert x["suffix_kept"] <= x["suffix_valid"] <= x["suffix_offered"] <= saved
        assert x["routes_saved"] <= x["witness_decisions"] <= 1
        assert not x["routes_saved"] or r["event"] == "0"
        if arm == "R233-D":
            assert not any(x[k] for k in TRACKING if k != "bend_selected")
        else:
            assert x["feedback_attempts"] == feedback
            assert x["corrected"] <= feedback
            assert x["feedback_valid"] <= min(x["suffix_valid"], feedback)
            assert x["turn_saved"] <= x["feedback_saved"] <= x["routes_saved"]
            assert x["blocked_switch"] <= x["suffix_kept"]
            assert x["safer"] + x["faster"] + x["suffix_kept"] == x["verified_choices"]
            assert x["verified_choices"] <= x["suffix_valid"]
            assert x["directional_scales"] <= x["paired_scales"]
            assert x["aligned_turn"] + x["opposed_turn"] <= x["bend_selected"]
        saved, feedback = x["routes_saved"], x["feedback_saved"]


def validate(scene, cls, seed, task, arm, seq):
    outcome, error = replay(cls, seed, task, arm, seq)
    if arm in ARMS:
        check_plan(arm, seq)
    if arm == "shoot":
        for row, ref in zip(seq, shoot(scene, cls, seed, task), strict=True):
            assert row["action"] == ref["action"] and int(row["calls"]) == ref["calls"]
    return outcome, error


def audit(files):
    trials = defaultdict(list)
    for file in files:
        with file.open(newline="") as fp:
            reader = csv.DictReader(fp)
            assert reader.fieldnames == COLUMNS
            for r in reader:
                trials[r["scene"], int(r["seed"]), r["task"], r["arm"]].append(r)
    merged, summary = [], []
    for scene, (cls, start, tasks) in DESIGNS.items():
        arms = [*ARMS, "direct", "shoot"]
        if cls is not Limited:
            arms.append("bend")
        for arm in arms:
            counts = Counter()
            error = cpu = 0.0
            for seed in range(start, start + 6):
                for task in tasks:
                    if scene == "gust" and arm == ARMS[0]:
                        old, new = Offset(seed, task), cls(seed, task)
                        np.testing.assert_array_equal(old.s, new.s)
                        np.testing.assert_array_equal(old.post, new.post)
                        np.testing.assert_array_equal(old.wind * 3, new.wind)
                    key = scene, seed, task, arm
                    seq = sorted(trials.pop(key), key=lambda r: int(r["step"]))
                    outcome, diff = validate(scene, cls, seed, task, arm, seq)
                    counts[outcome + "_cuts" if outcome in ("cpu", "calls") else outcome] += 1
                    error = max(error, diff)
                    merged.extend(seq)
                    for row in seq:
                        cpu += float(row["cpu"])
                        counts["calls"] += int(row["calls"])
                        counts["executed"] += int(not row["cut"])
                        if row["event"] == "0" and row["suffix_valid"] == "1":
                            counts["continuing_valid"] += 1
                            counts["replaced"] += int(row["suffix_kept"] == "0")
                        for k in METRICS:
                            counts[k] += int(row[k] or 0)
            summary.append(
                dict(
                    scene=scene,
                    arm=arm,
                    episodes=6 * len(tasks),
                    **{
                        k: counts[k]
                        for k in (
                            "success",
                            "limit",
                            "post",
                            "boundary",
                            "cpu_cuts",
                            "calls_cuts",
                            "executed",
                            "calls",
                        )
                    },
                    continuing_valid=counts["continuing_valid"] if arm in ARMS else "",
                    replaced=counts["replaced"] if arm in ARMS else "",
                    cpu_seconds=round(cpu, 6),
                    max_replay_error=round(error, 9),
                    **{k: counts[k] if arm in ARMS else "" for k in METRICS},
                )
            )
    assert not trials, list(trials)[:5]
    return merged, summary


def write(path, rows):
    with path.open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rows, results = audit(args.paths)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for scene in DESIGNS:
            write(args.output / (scene + ".csv"), [r for r in rows if r["scene"] == scene])
        write(args.output / "summary.csv", results)
    for r in results:
        print(
            r["scene"], r["arm"], r["success"], "/", r["episodes"], r["calls"], r["cpu_seconds"]
        )

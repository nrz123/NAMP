"""Replay both batches. Check resource accounting and diagnose the initial velocity box."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_post import Offset
from benchmarks.flight233_replay import replay
from benchmarks.flight234 import Gust
from benchmarks.flight234_reference import shoot
from benchmarks.flight234_summary import write
from benchmarks.flight235 import (
    ARMS,
    COLUMNS,
    COSTS,
    DESIGNS,
    DETAILS,
    EXTRA,
    HOLDOUT,
    PLANNERS,
)
from benchmarks.flight235_reference import rolling, select
from experiments.flight224 import DEFAULT
from scenarios.flight_guidance import RouteGuidance

METRICS = (*COSTS, *DETAILS, *EXTRA)
OUTCOMES = ("success", "limit", "post", "boundary", "cpu_cuts", "calls_cuts")


def diagnostic(cls, seed, task):
    """Offline only. Follow the initial rolling choice without the planner's box."""
    env = cls(seed, task)
    if cls is Gust:
        old = Offset(seed, task)
        np.testing.assert_array_equal(old.s, env.s)
        np.testing.assert_array_equal(old.post, env.post)
        np.testing.assert_array_equal(old.wind * 3, env.wind)
    env.begin()
    env.call_budget = 8000
    g = RouteGuidance(env)
    policy = select(env, g, None)
    delta = np.zeros(12)
    x = env.s.copy()
    for i in range(policy.remaining):
        x = env.predict(x, policy.action(g, x, i))
        delta = np.maximum(delta, abs(env.feat(x) - np.array(env.feat(env.s))))
        if env.event(x):
            break
    axes = set(np.flatnonzero(delta > DEFAULT.radii))
    if env.event(x) != 1:
        status = "no_goal"
    elif not axes:
        status = "inside"
    elif axes <= {6, 7} and max(delta[6:8]) <= 8:
        status = "velocity_only"
    else:
        status = "other"
    return status, round(max(delta[6:8]), 6)


def check_plan(arm, rows):
    streak = 0
    for step, r in enumerate(rows, 1):
        if r["cut"]:
            assert not r["iterations"]
            continue
        x = {k: int(r[k]) for k in METRICS}
        assert min(x.values()) >= 0
        assert int(r["calls"]) == 57 * (step == 1) + sum(
            x[k] for k in (*COSTS, "screen_calls", "repair_calls")
        )
        assert x["partial_controls"] <= 10 and x["refinement_calls"] <= 32
        assert x["review_calls"] <= 112
        assert max(x["fine05"], x["coarse05"]) <= 24
        assert x["directional_scales"] <= x["paired_scales"]
        if arm == "R235-T":
            assert max(x["fine05"], x["coarse05"]) <= 17 - step
        if arm == "R234":
            assert x["iterations"] > 0 and not any(x[k] for k in EXTRA[:-2])
            continue
        assert x["prefix"] + x["refreshed"] + x["proposed"] + x["full"] == 1
        assert (x["iterations"] > 0) == bool(x["full"])
        # R242 can escalate an accepted screen after a separate risk preview.
        assert x["tight"] + x["no_hit"] + r.get("escalated", 0) == x["full"]
        assert x["repair_selected"] <= min(x["repairs"], x["full"])
        assert x["repairs"] <= 14 * x["full"]
        assert x["proposed"] + x["refreshed"] <= x["screen_hits"] <= 1 - x["full"]
        assert x["renewed"] + x["prior_lost"] <= x["proposed"] + x["full"]
        assert not (x["large_error"] and x["prefix"])
        assert step != 1 or not (x["prefix"] or x["refreshed"])
        if not x["full"]:
            assert not any(x[k] for k in (*COSTS, *DETAILS, "repair_calls"))
        if x["prefix"]:
            assert 0 < x["screen_calls"] - r.get("preview_calls", 0) <= 2
        streak = streak + 1 if x["prefix"] else 0
        assert streak <= 2


def verify(scene, cls, seed, task, arm, seq):
    outcome, error = replay(cls, seed, task, arm, seq)
    if arm in PLANNERS:
        check_plan(arm, seq)
    else:
        reference = rolling if arm == "rolling" else shoot
        for r, ref in zip(seq, reference(scene, cls, seed, task), strict=True):
            assert not any(r[k] for k in METRICS)
            assert r["action"] == ref["action"] and int(r["calls"]) == ref["calls"]
    return outcome, error


def audit(files):
    trials = defaultdict(list)
    for file in files:
        with file.open(newline="") as fp:
            reader = csv.DictReader(fp)
            assert reader.fieldnames == COLUMNS
            for r in reader:
                trials[r["scene"], int(r["seed"]), r["task"], r["arm"]].append(r)
    merged, summary, episodes = defaultdict(list), [], []
    for batch, shift, arms in (("initial", 0, ARMS), ("holdout", 6, HOLDOUT)):
        for scene, (cls, start, tasks) in DESIGNS.items():
            seeds = range(start + shift, start + shift + 6)
            diag = {(s, t): diagnostic(cls, s, t) for s in seeds for t in tasks}
            for arm in arms:
                counts = Counter()
                cpu = error = 0.0
                for (seed, task), (status, dv) in diag.items():
                    key = scene, seed, task, arm
                    seq = sorted(trials.pop(key), key=lambda r: int(r["step"]))
                    outcome, diff = verify(scene, cls, seed, task, arm, seq)
                    counts[outcome + "_cuts" if outcome in ("cpu", "calls") else outcome] += 1
                    merged[batch, scene].extend(seq)
                    error = max(error, diff)
                    total = sum(int(r["calls"]) for r in seq)
                    seconds = sum(float(r["cpu"]) for r in seq)
                    completed = [r for r in seq if not r["cut"]]
                    planned = [r for r in completed if int(r["iterations"] or 0)]
                    touched = any(int(r["coarse_goal"]) for r in planned)
                    counts.update(
                        calls=total,
                        executed=len(completed),
                        full_plans=len(planned),
                        used_full=int(bool(planned)),
                        coarse_touch=int(touched),
                        beyond_left=sum(
                            int(r["coarse05"]) > 17 - int(r["step"]) for r in planned
                        ),
                    )
                    cpu += seconds
                    for row in seq:
                        for k in METRICS:
                            counts[k] += int(row[k] or 0)
                    episodes.append(
                        dict(
                            batch=batch,
                            scene=scene,
                            seed=seed,
                            task=task,
                            arm=arm,
                            outcome=outcome,
                            executed=len(completed),
                            calls=total,
                            cpu_seconds=round(seconds, 8),
                            full_plans=len(planned),
                            coarse_touch=int(touched),
                            initial_route=status,
                            initial_dv=dv,
                        )
                    )
                assert sum(counts[k] for k in OUTCOMES) == len(diag)
                summary.append(
                    dict(
                        batch=batch,
                        scene=scene,
                        arm=arm,
                        episodes=len(diag),
                        **{k: counts[k] for k in (*OUTCOMES, "executed", "calls")},
                        cpu_seconds=round(cpu, 6),
                        max_replay_error=round(error, 9),
                        **{
                            k: counts[k] if arm in PLANNERS else ""
                            for k in (
                                "full_plans",
                                "used_full",
                                "coarse_touch",
                                "beyond_left",
                                *METRICS,
                            )
                        },
                    )
                )
    assert not trials, list(trials)[:5]
    return merged, summary, episodes


def compare(episodes):
    """Count matched changes in actual success, including budget failures."""
    groups = defaultdict(dict)
    for e in episodes:
        groups[e["batch"], e["scene"], e["seed"], e["task"]][e["arm"]] = e
    for batch, arms in (("initial", ARMS), ("holdout", HOLDOUT)):
        candidates = [d for key, d in groups.items() if key[0] == batch]
        for arm in arms:
            if arm == "R235-V":
                continue
            for bucket in ("all", "inside", "velocity_only", "other", "no_goal"):
                pairs = [
                    (d[arm], d["R235-V"])
                    for d in candidates
                    if bucket == "all" or d[arm]["initial_route"] == bucket
                ]
                if not pairs:
                    continue
                counts = Counter(
                    (a["outcome"] == "success", b["outcome"] == "success") for a, b in pairs
                )
                yield dict(
                    batch=batch,
                    reference=arm,
                    comparison="R235-V",
                    initial_route=bucket,
                    episodes=len(pairs),
                    both=counts[True, True],
                    gained=counts[False, True],
                    lost=counts[True, False],
                    neither=counts[False, False],
                    reference_calls=sum(a["calls"] for a, _ in pairs),
                    comparison_calls=sum(b["calls"] for _, b in pairs),
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rows, results, episodes = audit(args.paths)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for (batch, scene), group in rows.items():
            write(args.output / f"{batch}_{scene}.csv", group)
        write(args.output / "summary.csv", results)
        write(args.output / "episodes.csv", episodes)
        write(args.output / "pairs.csv", list(compare(episodes)))
    for r in results:
        print(
            r["batch"],
            r["scene"],
            r["arm"],
            r["success"],
            "/",
            r["episodes"],
            r["calls"],
            r["cpu_seconds"],
        )

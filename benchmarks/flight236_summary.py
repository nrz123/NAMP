"""Audit closed-loop hits, per-plan budgets and same-start changes for R236."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight235_reference import rolling
from benchmarks.flight235_summary import METRICS, OUTCOMES, check_plan
from benchmarks.flight236 import ARMS, COLUMNS, CONFIRM, DESIGNS, DIAGNOSTICS, GUARD, PLANNERS
from benchmarks.flight236_reference import reserve

BATCHES = (("study", 0, 12, ARMS), ("confirm", 12, 6, CONFIRM))
COUNTERS = (*METRICS, *DIAGNOSTICS)
SCENES = tuple(DESIGNS)
TOTALS = (*OUTCOMES, "executed", "calls", "height_fail")
SCHEDULE = ("used_full", "coarse_touch", "completed_full", "full_episodes_won")


def check_wind(scene, cls, seed, task):
    twin = {"gust": "offset", "wind_gates": "gates"}.get(scene)
    if twin is None:
        return
    a, b = DESIGNS[twin][0](seed, task), cls(seed, task)
    for name in ("s", "goal", "post"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    if hasattr(a, "centers"):
        np.testing.assert_array_equal(a.centers, b.centers)
    np.testing.assert_array_equal(3 * a.wind, b.wind)


def verify(scene, cls, seed, task, arm, seq):
    outcome, error = replay(cls, seed, task, arm, seq)
    if arm not in PLANNERS:
        control = rolling if arm == "rolling" else reserve
        for row, ref in zip(seq, control(scene, cls, seed, task), strict=True):
            assert not any(row[k] for k in COUNTERS)
            assert row["action"] == ref["action"] and int(row["calls"]) == ref["calls"]
    else:
        # All planning arms use R235-T's signed, time-limited graph and ledger.
        check_plan("R235-T", seq)
        for r in seq:
            if r["cut"]:
                continue
            x = {k: int(r[k]) for k in COUNTERS}
            assert min(x.values()) >= 0
            if arm == "R235-T":
                assert not any(x[k] for k in DIAGNOSTICS)
                continue
            assert x["early_choice"] <= 1 and x["bridge_choice"] <= 1
            assert x["late_replan"] == x["full"] * int(int(r["step"]) >= 14)
            assert x["incomplete_choice"] <= x["approach_choice"] <= x["full"]
            assert x["approach_choice"] + x["witness_decisions"] <= 1
            assert x["bound_escape"] <= x["route_probes"]
            assert x["repairs"] <= 13 * x["full"]
    return outcome, error


def summarize(batch, scene, arm, rows):
    cpu = sum(float(e["cpu_seconds"]) for e in rows)
    max_error = max(e["max_replay_error"] for e in rows)
    counts = Counter()
    for e in rows:
        result = e["outcome"]
        counts[result + "_cuts" if result in ("calls", "cpu") else result] += 1
        for k in (*TOTALS[len(OUTCOMES) :], *SCHEDULE, *COUNTERS):
            counts[k] += e.get(k, 0)
    assert sum(counts[k] for k in OUTCOMES) == len(rows)
    return dict(
        batch=batch,
        scene=scene,
        arm=arm,
        episodes=len(rows),
        **{k: counts[k] for k in TOTALS},
        cpu_seconds=round(cpu, 6),
        max_replay_error=round(max_error, 9),
        **{k: counts[k] if arm in PLANNERS else "" for k in (*SCHEDULE, *COUNTERS)},
    )


def contrasts(batch, scene, arms, episodes):
    comparison = "R236-G" if batch == "guard" else "R236-A"
    grouped = defaultdict(dict)
    for e in episodes:
        grouped[e["scene"], e["seed"], e["task"]][e["arm"]] = e["outcome"]
    for ref in arms:
        if ref == comparison:
            continue
        changes = Counter(
            (d[ref] == "success", d[comparison] == "success") for d in grouped.values()
        )
        yield dict(
            batch=batch,
            scene=scene,
            reference=ref,
            comparison=comparison,
            episodes=len(grouped),
            both=changes[True, True],
            gained=changes[False, True],
            lost=changes[True, False],
            neither=changes[False, False],
        )


def audit(files, guard=False):
    trials = defaultdict(list)
    for file in files:
        with file.open(newline="") as fp:
            reader = csv.DictReader(fp)
            assert reader.fieldnames == COLUMNS
            for r in reader:
                trials[r["scene"], int(r["seed"]), r["task"], r["arm"]].append(r)
    merged = defaultdict(list)
    summary, episodes, pairs = [], [], []
    batches = (("guard", 18, 6, GUARD),) if guard else BATCHES
    for batch, shift, n, arms in batches:
        current = []
        for scene, (cls, start, tasks) in DESIGNS.items():
            for seed in range(start + shift, start + shift + n):
                for task in tasks:
                    check_wind(scene, cls, seed, task)
                    for arm in arms:
                        key = scene, seed, task, arm
                        seq = sorted(trials.pop(key), key=lambda r: int(r["step"]))
                        outcome, error = verify(scene, cls, seed, task, arm, seq)
                        merged[batch, scene].extend(seq)
                        done = [r for r in seq if not r["cut"]]
                        full = sum(int(r["iterations"] or 0) > 0 for r in done)
                        touched = any(int(r["coarse_goal"] or 0) for r in done)
                        episode = dict(
                            batch=batch,
                            scene=scene,
                            seed=seed,
                            task=task,
                            arm=arm,
                            outcome=outcome,
                            executed=len(done),
                            calls=sum(int(r["calls"]) for r in seq),
                            cpu_seconds=round(sum(float(r["cpu"]) for r in seq), 8),
                            max_replay_error=error,
                            height_fail=int(
                                outcome == "boundary" and abs(float(done[-1]["height"])) >= 1
                            ),
                            completed_full=full,
                            used_full=int(full > 0),
                            coarse_touch=int(touched),
                            full_episodes_won=int(full > 0 and outcome == "success"),
                        )
                        episodes.append(
                            dict(
                                **episode,
                                max_height=max(
                                    (abs(float(r["height"])) for r in done), default=None
                                ),
                                final_distance=done[-1]["distance"] if done else "",
                            )
                        )
                        episode.update({k: sum(int(r[k] or 0) for r in seq) for k in COUNTERS})
                        current.append(episode)
        for scene in (*SCENES, "standard", "all"):
            rows = [
                e
                for e in current
                if e["scene"] == scene
                or scene == "all"
                or (scene == "standard" and e["scene"] != "wind_gates")
            ]
            for arm in arms:
                summary.append(
                    summarize(batch, scene, arm, [e for e in rows if e["arm"] == arm])
                )
            pairs.extend(contrasts(batch, scene, arms, rows))
    assert not trials, list(trials)[:5]
    return merged, summary, episodes, pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--guard", action="store_true", help="verify the third cohort separately")
    args = ap.parse_args()
    data, results, episodes, pairs = audit(args.paths, args.guard)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for (batch, scene), rows in data.items():
            write(args.output / f"{batch}_{scene}.csv", rows)
        for name, rows in [("summary", results), ("episodes", episodes), ("pairs", pairs)]:
            write(args.output / f"{name}.csv", rows)
    for r in results:
        print(
            *(
                r[k]
                for k in (
                    "batch",
                    "scene",
                    "arm",
                    "success",
                    "episodes",
                    "limit",
                    "post",
                    "cpu_cuts",
                    "calls",
                    "cpu_seconds",
                )
            )
        )

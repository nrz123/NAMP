"""Audit R237 trajectories and same-start outcomes without pooling the seeds as IID."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight235_summary import OUTCOMES
from benchmarks.flight236_summary import COUNTERS, verify
from benchmarks.flight237 import ARMS, COLUMNS, PLANNER, REFERENCES, SEEDS, TASKS, designs
from benchmarks.flight237_reference import control
from benchmarks.flight237_replay import check_pair, geometry
from scenarios.flight237 import OPENINGS


def episode(scene, cls, seed, task, arm, seq, rebuild):
    if arm == PLANNER:
        outcome, error = verify(scene, cls, seed, task, arm, seq)
    else:
        outcome, error = replay(cls, seed, task, arm, seq)
        assert not any(row[k] for row in seq for k in COUNTERS)
        if rebuild:
            for row, ref in zip(seq, control(scene, cls, seed, task, arm), strict=True):
                assert row["action"] == ref["action"] and int(row["calls"]) == ref["calls"]
    done = [r for r in seq if not r["cut"]]
    turn, cert = geometry(cls, seed, task, seq, outcome)
    full = [r for r in done if r["full"] == "1"]
    return dict(
        scene=scene,
        seed=seed,
        task=task,
        arm=arm,
        outcome=outcome,
        steps=len(done),
        calls=sum(int(r["calls"]) for r in seq),
        cpu=round(sum(float(r["cpu"]) for r in seq), 8),
        over150ms=sum(float(r["cpu"]) > 0.15 for r in seq),
        max_replay_error=round(error, 9),
        first_tilt=round(turn, 8),
        forced_substep=cert,
        height_fail=int(outcome == "boundary" and abs(float(done[-1]["height"])) >= 1),
        full=len(full),
        first_full=int(full[0]["step"]) if full else 0,
        repairs=sum(int(r["repair_selected"]) for r in full),
        fine_touch=sum(int(r["fine_goal"]) for r in full),
        coarse_touch=sum(int(r["coarse_goal"]) for r in full),
        coarse_graphs=sum(int(r["coarse_graphs"]) for r in full),
        reach6=sum(int(r["coarse05"]) >= 6 for r in full),
        max_coarse05=max((int(r["coarse05"]) for r in full), default=0),
    )


def summarize(course, task, arm, rows):
    counts = Counter(r["outcome"] for r in rows)
    costs = ("steps", "calls", "over150ms", "height_fail")
    metrics = ("full", "repairs", "fine_touch", "coarse_touch", "coarse_graphs", "reach6")
    assert len(rows) == sum(counts.values()) and rows
    return dict(
        course=course,
        task=task,
        arm=arm,
        episodes=len(rows),
        **{k: counts[k.removesuffix("_cuts")] for k in OUTCOMES},
        certified=sum(r["forced_substep"] > 0 for r in rows),
        **{k: sum(r[k] for r in rows) for k in costs},
        cpu_seconds=round(sum(r["cpu"] for r in rows), 6),
        **{k: sum(r[k] for r in rows) if arm == PLANNER else "" for k in metrics},
        full_episodes=sum(r["full"] > 0 for r in rows) if arm == PLANNER else "",
        max_replay_error=max(r["max_replay_error"] for r in rows),
    )


def contrasts(pairs):
    comparisons = [(a, PLANNER) for a in REFERENCES] + [
        ("short2", "short4"),
        ("short4", "short6"),
        ("short6", "reserve"),
        ("delay2", "reserve"),
        ("delay4", "reserve"),
        ("reserve", "pool"),
    ]
    for ref, test in comparisons:
        wins = Counter()
        changes = Counter()
        for (_, seed, _), arms in pairs.items():
            a = arms[ref]["outcome"] == "success"
            b = arms[test]["outcome"] == "success"
            wins[a, b] += 1
            changes[seed] += int(b) - int(a)
        yield dict(
            reference=ref,
            comparison=test,
            episodes=len(pairs),
            both=wins[True, True],
            gained=wins[False, True],
            lost=wins[True, False],
            neither=wins[False, False],
            net_better_seeds=sum(x > 0 for x in changes.values()),
            net_worse_seeds=sum(x < 0 for x in changes.values()),
            net_tied_seeds=sum(x == 0 for x in changes.values()),
        )


def audit(paths, output, rebuild=False):
    scenes = dict(designs())
    trials = defaultdict(list)
    for path in paths:
        with path.open(newline="") as fp:
            reader = csv.DictReader(fp)
            assert reader.fieldnames == COLUMNS
            for row in reader:
                trials[row["scene"], int(row["seed"]), row["task"], row["arm"]].append(row)
    merged = defaultdict(list)
    pairs = defaultdict(dict)
    mirrors = defaultdict(Counter)
    episodes = []
    for course in OPENINGS:
        left, right = course + "-1", course + "+1"
        for seed in SEEDS:
            for task in TASKS:
                check_pair(scenes[left], scenes[right], seed, task)
                for arm in ARMS:
                    actions = []
                    turns = []
                    for scene in (left, right):
                        key = scene, seed, task, arm
                        seq = sorted(trials.pop(key), key=lambda r: int(r["step"]))
                        e = episode(scene, scenes[scene], seed, task, arm, seq, rebuild)
                        episodes.append(e)
                        merged[arm].extend(seq)
                        pairs[scene, seed, task][arm] = e
                        actions.append([r["action"] for r in seq if not r["cut"]])
                        turns.append(e["first_tilt"])
                    if arm.startswith("delay"):
                        delay = int(arm[-1])
                        n = min(delay, *map(len, actions))
                        assert actions[0][:n] == actions[1][:n]
                    counts = mirrors[arm]
                    counts["pairs"] += 1
                    if all(actions):
                        counts["two_starts"] += 1
                        counts["same_first"] += int(actions[0][0] == actions[1][0])
                        counts["both_toward"] += int(turns[0] < 0 < turns[1])
                    counts["both_success"] += int(
                        all(
                            pairs[s, seed, task][arm]["outcome"] == "success"
                            for s in (left, right)
                        )
                    )
    assert not trials
    summary = []
    for course in ("all", *OPENINGS):
        for task in ("all", *TASKS):
            for arm in ARMS:
                rows = [
                    r
                    for r in episodes
                    if r["arm"] == arm
                    and (course == "all" or r["scene"][:-2] == course)
                    and (task == "all" or r["task"] == task)
                ]
                summary.append(summarize(course, task, arm, rows))
    (output / "traces").mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        write(output / "traces" / (arm + ".csv"), merged[arm])
    write(output / "episodes.csv", episodes)
    write(output / "summary.csv", summary)
    write(output / "contrasts.csv", list(contrasts(pairs)))
    write(output / "mirrors.csv", [dict(arm=k, **v) for k, v in mirrors.items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rebuild-controls", action="store_true")
    args = ap.parse_args()
    audit(args.paths, args.output, args.rebuild_controls)

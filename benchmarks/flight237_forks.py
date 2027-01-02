"""Post hoc forks at the first displayed action change on discordant R237 outcomes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight235_reference import select
from benchmarks.flight237 import PLANNER, designs
from benchmarks.flight237_reference import expanded
from namp.deadline import departures
from scenarios.flight_guidance import RouteGuidance


def action(row):
    return tuple(map(float, row["action"].split()))


def different(a, b):
    # The planner log uses six significant digits and rolling logs retain
    # the complete command. Compare only what can be resolved in both logs.
    return any(float(f"{x:g}") != y for x, y in zip(action(a), action(b), strict=True))


def branch(cls, seed, task, prefix, first, policies):
    env = cls(seed, task)
    env.call_budget = 8000
    guidance = RouteGuidance(env)
    for row in prefix:
        env.step(action(row))
        assert not env.event(env.s)
    env.step(action(first))
    prior = None
    while not env.event(env.s) and env.steps < env.limit:
        env.begin()
        plan = select(env, guidance, prior, policies)
        env.step(plan.action(guidance, env.s))
        prior = plan.advance()
    return int(env.event(env.s)), env.steps


def forks(root):
    groups = defaultdict(dict)
    scenes = dict(designs())
    for arm in (PLANNER, "reserve"):
        with (root / "traces" / (arm + ".csv")).open(newline="") as fp:
            for r in csv.DictReader(fp):
                key = r["scene"], int(r["seed"]), r["task"]
                groups[key].setdefault(arm, []).append(r)
    for (scene, seed, task), pair in groups.items():
        ref, planner = pair["reserve"], pair[PLANNER]
        if ref[-1]["event"] == planner[-1]["event"] or planner[-1]["cut"]:
            continue
        i = next((i for i, (a, b) in enumerate(zip(ref, planner)) if different(a, b)), None)
        if i is None:
            raise ValueError("unresolved divergence")
        for label, policies in (("basic", departures), ("expanded", expanded)):

            def follow(first):
                return branch(scenes[scene], seed, task, ref[:i], first, policies)

            a, na = follow(ref[i])
            b, nb = follow(planner[i])
            yield dict(
                scene=scene,
                seed=seed,
                task=task,
                first_change=i + 1,
                observed_reserve=ref[-1]["event"],
                observed_planner=planner[-1]["event"],
                full=planner[i]["full"],
                repair=planner[i]["repair_selected"],
                reserve_action=ref[i]["action"],
                planner_action=planner[i]["action"],
                continuation=label,
                after_reserve=a,
                after_planner=b,
                steps_reserve=na,
                steps_planner=nb,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = list(forks(args.root))
    if rows:
        write(args.output, rows)
    else:
        print("No discordant executed outcomes")

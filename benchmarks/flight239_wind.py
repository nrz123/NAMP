"""Offline diagnostic only. Freeze an adopted route, retain its state feedback."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239 import COLUMNS, SEEDS
from namp.deadline import Departure
from scenarios.flight_guidance import LocalClearance

DRAWS = 16


def replay_route(env, first, plan):
    """The first two rows use no further wind and the actual suffix respectively."""
    g = LocalClearance(env)
    start = env.steps
    winds = [np.zeros_like(env.wind), env.wind.copy()]
    for draw in range(DRAWS):
        env.resample_future(10000000 + env.seed * 512 + start * DRAWS + draw)
        winds.append(env.wind.copy())
    env.wind[:] = winds[1]
    winds = np.asarray(winds)
    x = np.tile(env.s, (len(winds), 1))
    outcome = np.zeros(len(winds), dtype=int)
    stopped = np.zeros_like(outcome)
    for i in range(plan.remaining + 1):
        ids = np.flatnonzero(outcome == 0)
        if not len(ids):
            break
        actions = [first if not i else plan.action(g, x[j], i - 1) for j in ids]
        x[ids] = env.predict_many(x[ids], actions)
        x[ids, 6:9] += winds[ids, start + i]
        outcome[ids] = [env.event(z) for z in x[ids]]
        stopped[ids] = i + 1
    assert outcome[0] == 1
    return outcome, stopped


def audit(paths):
    groups = trials(paths, COLUMNS)
    designs = dict(courses())
    for (scene, seed, task, arm), seq in sorted(groups.items()):
        if arm not in ("geometry", "value") or not any(r["routes"] for r in seq):
            continue
        env = designs[scene](seed, task)
        for row in seq:
            if row["cut"]:
                break
            u = tuple(map(float, row["action"].split()))
            log = json.loads(row["routes"]) if row["routes"] else None
            if log and log["adopted"] >= 0:
                plan = Departure(*json.loads(row["policy"]))
                original = log["selected"][log["adopted"]]
                assert original[3] and plan.remaining == env.limit - env.steps - 1
                outcome, stopped = replay_route(env, u, plan)
                assert stopped[0] == original[4]
                yield dict(
                    split="primary" if seed in SEEDS else "replication",
                    scene=scene,
                    seed=seed,
                    task=task,
                    arm=arm,
                    step=env.steps + 1,
                    joint=original[5],
                    forecast_depth=int(stopped[0]),
                    recorded_wind=int(outcome[1]),
                    closed_success=int(seq[-1]["event"] == "1"),
                    cut=seq[-1]["cut"],
                    draws=DRAWS,
                    wins=int(sum(outcome[2:] == 1)),
                    failures=int(sum(outcome[2:] < 0)),
                )
            env.step(u)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    write(args.output, list(audit(args.paths)))

"""R146 同一冻结快照下，在全新六步任务比较场景锚点和规划预算。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.inertia import ARCHIVE, FULL, H, environment, read, rollout
from namp.training import _digest, _save
from scenarios.inertia_lane import LaneAnchor

SOURCE = ARCHIVE / "145006/learner.json.gz"
RESULT = ARCHIVE.parent / "navigation146"
CASES = range(146101, 146173)
CONFIGS = dict(
    base=FULL,
    lane=FULL,
    small=replace(FULL, samples=2, sample_cap=4, budget=8, budget_cap=10),
    single=replace(FULL, max_scales=1),
)
CONFIGS["tight"] = CONFIGS["small"]
ARMS = (*CONFIGS, "greedy")


def setup(case, arm):
    env = environment(case)
    if arm != "base":
        env.waypoint_reward = LaneAnchor(env)
    return env


def greedy(env):
    """相同几何奖励的一步控制。只选九个代表动作，保留真实碰撞判定。"""
    initial = env.s.tolist()
    steps = []
    while env.steps < H and not env.event(env.s):
        candidates = []
        for a in env.actions:
            s = env.predict(env.s, a)
            value = env.gamma * (env.event(s) or env.waypoint_reward(s))
            candidates.append((a.tolist(), value))
        choice = int(np.argmax([q for a, q in candidates]))
        action = candidates[choice][0]
        env.step(action)
        steps.append(
            dict(
                action=action,
                state=env.s.tolist(),
                candidates=candidates,
                calls=len(candidates),
            )
        )
    return dict(
        case=env.seed,
        initial=initial,
        arm="greedy",
        source=None,
        steps=steps,
        outcome=env.outcome(env.s),
        metrics={},
    )


def evaluate(case, arm):
    env = setup(case, arm)
    if arm == "greedy":
        return greedy(env)
    limit = None
    if arm == "tight":
        limit = np.array([env.radius] * 2 + [env.stop_speed] * 2) / 8
    return rollout(
        env, CONFIGS[arm], "full" if arm == "base" else arm, SOURCE, frame_limit=limit
    )


def job(spec):
    folder, case, arm = spec
    path = folder / f"{arm}_{case}.json.gz"
    if path.exists():
        r = read(path)
        assert r["case"] == case and r["arm"] == ("full" if arm == "base" else arm)
        assert r["source"] == (None if arm == "greedy" else _digest(read(SOURCE)))
        return
    r = evaluate(case, arm)
    _save(path, r)
    print(case, arm, r["outcome"], len(r["steps"]), r["steps"][0]["calls"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [(args.folder, c, a) for c in CASES for a in dict.fromkeys(args.arms)]
    with get_context("spawn").Pool(args.workers, maxtasksperchild=15) as pool:
        list(pool.imap_unordered(job, jobs, chunksize=1))

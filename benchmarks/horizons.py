"""R149 复核长时域闭环、控制对照、可行性与首次失去可行后续的时间。"""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.diverse import BASELINES, baseline, check, training
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import certificate, first_loss
from experiments.diverse import CFG, read
from experiments.horizons import ARCHIVE, TASKS, TEST, TRAIN, donor, transfer
from namp.training import _save

CONTROLS = (*BASELINES, "beam12")
PHASES = ("before", "after", *CONTROLS)


def beam(env):
    """以累计折扣奖励保留最多八个前缀。只执行首动作，然后重新规划。"""
    frontier = [(0.0, env.s, None)]
    for i in range(min(12, env.limit - env.steps)):
        children = []
        for value, s, first in frontier:
            if env.event(s):
                children.append((value, s, first))
                continue
            for u in env.actions:
                y = env.predict(s, u)
                reward = env.event(y) or env.waypoint_reward(y)
                children.append((value + env.gamma**i * reward, y, u if i == 0 else first))
        frontier = sorted(children, key=lambda x: -x[0])[:8]
        if all(env.event(s) for _, s, _ in frontier):
            break
    return frontier[0][2]


def control(task, phase, case):
    return baseline(task, phase, case, tasks=TASKS, policy=beam if phase == "beam12" else None)


def outcome(task, env):
    assert env.event(env.s) or env.steps == env.limit
    return env.outcome(env.s)


def reference(task, case):
    env = TASKS[task][0](case)
    margin, actions = certificate(env, env.s, env.limit)
    # 最大公共余量为正时，直接将整条连续控制序列代入原模型核对。
    assert np.max(abs(actions)) <= 1 + 1e-8
    possible = int(margin >= -1e-8)
    if possible:
        for u in actions:
            assert not env.event(env.step([u]))
    return dict(
        task=task,
        case=case,
        amplitude=env.amplitude,
        feasible=possible,
        margin=round(margin, 9),
    )


def summarize(rows):
    valid = [x for x in rows if x["feasible"]]
    return dict(
        task=rows[0]["task"],
        phase=rows[0]["phase"],
        n=len(rows),
        feasible=len(valid),
        success=sum(x["success"] for x in rows),
        mean_steps=mean(x["steps"] for x in rows),
        mean_calls=mean(x["calls"] for x in rows),
        feasible_fail=len(valid) - sum(x["success"] for x in valid),
        beyond3=sum((x["forced_by"] or 0) > 3 for x in valid),
        tree_hits=sum(x["tree_hits"] for x in rows),
    )


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == asdict(CFG)
    train, episodes, paired, summary = [], [], [], []
    for task, (make, _) in TASKS.items():
        train.extend(
            training(
                folder,
                task,
                tasks=TASKS,
                cases=TRAIN,
                start=transfer,
                previous=donor,
                outcome=outcome,
            )
        )
        ref = {c: reference(task, c) for c in TEST}
        for phase in PHASES:
            archive = folder / task / f"{phase}.json.gz"
            if phase in CONTROLS:
                logs = [control(task, phase, c) for c in TEST]
            elif pack:
                logs = [read(folder / task / f"{phase}_{c}.json.gz") for c in TEST]
                _save(archive, logs)
            else:
                logs = read(archive)
            for c, r in zip(TEST, logs, strict=True):
                x = check(
                    folder,
                    task,
                    phase,
                    c,
                    r,
                    replan,
                    tasks=TASKS,
                    controls=CONTROLS,
                    classify=outcome,
                )
                possible = ref[c]["feasible"]
                assert not x["success"] or possible
                loss, forced = (None, None)
                if possible and not x["success"]:
                    loss, forced = first_loss(make(c), r["path"])
                ref[c][phase] = x["success"]
                episodes.append(dict(**x, feasible=possible, first_loss=loss, forced_by=forced))
            summary.append(summarize(episodes[-len(TEST) :]))
        for prev, post in zip(
            read(folder / task / "before.json.gz"),
            read(folder / task / "after.json.gz"),
            strict=True,
        ):
            c = prev["case"]
            ref[c]["actions_changed"] = int(
                [s["action"] for s in prev["path"]] != [s["action"] for s in post["path"]]
            )
        paired.extend(ref.values())
        print(
            task,
            summary[-1]["feasible"],
            [x["success"] for x in summary[-len(PHASES) :]],
            flush=True,
        )
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", paired),
        ("summary", summary),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)

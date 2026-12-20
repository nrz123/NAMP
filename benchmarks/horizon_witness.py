"""独立离线检查。通过单位脉冲直接求每个决策对整条轨迹的影响，再求整数可行解。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import feasible
from experiments.diverse import read
from experiments.horizons import ARCHIVE, TASKS, TEST
from namp.training import _save


def solve(env):
    n = env.limit - env.steps

    def rollout(controls):
        state = env.s
        path = []
        # 即使零控制越界也继续计算，利用合成方程在边界之外仍为仿射这一性质。
        for u in controls:
            state = env.transition(state, [u])
            path.extend(state[:2])
        return np.array(path)

    np.testing.assert_array_equal(np.sort(env.actions[:, 0]), np.arange(-2, 3) / 2)
    base = rollout(np.zeros(n))
    matrix = np.column_stack([rollout(u) - base for u in 0.5 * np.eye(n)])
    low, high = np.tile(env.bounds, (n, 1)).T
    r = milp(
        np.zeros(n),
        integrality=1,
        bounds=Bounds(-2, 2),
        constraints=LinearConstraint(matrix, low - base, high - base),
    )
    if r.status == 2:
        return None
    assert r.success, r.message
    return (np.rint(r.x) * 0.5).tolist()


def alternatives(folder):
    """补充审计。到首次失去可行后续之前，保留已经实际执行的全部动作。"""
    with (folder / "episodes.csv").open() as f:
        loss = {
            (r["task"], int(r["case"])): int(r["first_loss"])
            for r in csv.DictReader(f)
            if r["phase"] == "after" and r["first_loss"]
        }
    for task, (make, _) in TASKS.items():
        for r in read(folder / task / "after.json.gz"):
            c = r["case"]
            if (task, c) not in loss:
                continue
            k = loss[task, c]
            env = make(c)
            for s in r["path"][: k - 1]:
                assert not env.event(env.step(s["action"]))
            remaining = env.limit - k
            choice = r["path"][k - 1]["action"]
            assert not feasible(env, env.predict(env.s, choice), remaining)
            keep = [
                float(u[0])
                for u in env.actions
                if feasible(env, env.predict(env.s, u), remaining)
            ]
            # 另查从这个时刻开始能否完全只用代表动作通过，并重放一条解。
            witness = solve(env)
            if witness is not None:
                assert witness[0] in keep
                for u in witness:
                    assert not env.event(env.step([u]))
                assert env.steps == env.limit
            yield dict(
                task=task,
                case=c,
                step=k,
                executed=choice[0],
                grid_first=len(keep),
                choices=keep,
                grid_sequence=int(witness is not None),
                witness=witness,
            )


def audit(folder, pack, solve_again):
    with (folder / "pairs.csv").open() as f:
        labels = {(r["task"], int(r["case"])): int(r["feasible"]) for r in csv.DictReader(f)}
    target = folder / "witness.json.gz"
    logs = [] if pack else read(target)
    count = 0
    for task, (make, _) in TASKS.items():
        for case in TEST:
            env = make(case)
            if pack:
                logs.append(dict(task=task, case=case, actions=solve(env)))
            r = logs[count]
            count += 1
            assert (r["task"], r["case"]) == (task, case)
            ok = labels[task, case]
            assert (r["actions"] is not None) == bool(ok)
            if solve_again:
                assert (solve(env) is not None) == bool(ok)
            if ok:
                assert len(r["actions"]) == env.limit
                for u in r["actions"]:
                    assert u in env.actions[:, 0]
                    assert not env.event(env.step([u]))
    assert len(labels) == len(logs) == count
    print("verified", sum(labels.values()), "of", count)
    if pack:
        _save(target, logs)
    verify_csv(folder, "alternatives", list(alternatives(folder)), pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--solve-again", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.solve_again)

"""R144 事后可达性核验。可看真实风场的离线求解器只用于生成存在性证据。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from benchmarks.flight_comparison import ARCHIVE
from benchmarks.flight_trials import verify_csv
from experiments.continuation import read
from experiments.flight_clearance import ClearanceTrial
from experiments.flight_comparison import CASES
from namp.training import _save


def verify(case, actions):
    """重新创建执行端。必须在全部子步无碰撞且成功越过终点才算找到可行解。"""
    env = ClearanceTrial(case, "lag36")
    assert np.shape(actions) == (env.limit, 2) and np.max(np.abs(actions)) <= 1
    for action in actions:
        assert not env.event(env.s)
        env.step(action)
        if env.event(env.s):
            break
    return dict(
        case=case,
        gates=len(env.gates),
        steps=env.steps,
        outcome=env.outcome(env.s),
        gate_margin=min(env.margins.values(), default=None),
        boundary_gap=env.boundary_gap,
        max_action=float(np.max(np.abs(actions))),
    )


def solve(case):
    env = ClearanceTrial(case, "lag36")
    gates = {int(x * 2) - 1: (y, z) for x, y, z in env.gates}
    start = env.s.copy()

    def residual(u, refine=False):
        # 试探解允许穿过门框以获得定长的各门偏差。碰撞只在独立回放时判定成败。
        env.s, env.steps, env.previous = start.copy(), 0, (9.81, 0.0)
        env.contact = None
        env.margins.clear()
        env.boundary_gap = float("inf")
        offsets = []
        for i, action in enumerate(u.reshape(-1, 2)):
            s = env.step(action)
            if i in gates:
                offsets.extend(s[1:3] - gates[i])
        error = np.array(offsets)
        end = 0.1 * (s[1:3] - [0, 2])
        if refine:
            # 先压缩最大偏差，允许在相邻门之间重新分配余量。
            return np.r_[np.maximum(0, abs(error) - 0.19), 0.065 * error, 0.015 * u, end]
        return np.r_[error, 0.07 * u, end]

    seq = least_squares(residual, np.zeros(2 * env.limit), bounds=(-1, 1), max_nfev=24).x
    if verify(case, seq.reshape(-1, 2))["outcome"] != "goal":
        seq = least_squares(residual, seq, bounds=(-1, 1), args=(True,), max_nfev=55).x
    return seq.reshape(-1, 2).tolist()


def audit(folder, generate=False):
    path = folder / "witnesses.json.gz"
    if generate:
        folder.mkdir(parents=True, exist_ok=True)
        records = [dict(case=i, actions=solve(i)) for i in CASES]
    else:
        records = read(path)
    assert [r["case"] for r in records] == list(CASES)
    rows = [verify(r["case"], r["actions"]) for r in records]
    if generate:
        _save(path, records)
    verify_csv(folder, "feasibility", rows, generate)
    goals = [r for r in rows if r["outcome"] == "goal"]
    print("verified", len(goals), "of", len(rows), "unresolved", len(rows) - len(goals))
    if goals:
        print("minimum gate clearance", min(r["gate_margin"] for r in goals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.generate)

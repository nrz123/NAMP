"""重放 R138 配对轨迹。仅使用记录的控制量，重新测量过门偏差和门边余量。"""

import csv
import json
from collections import defaultdict
from math import hypot
from pathlib import Path
from statistics import mean

import numpy as np

from scenarios.navigation import DroneGates


def replay(row):
    env = DroneGates(int(row["case"]), gate_anchor_peak=float(row["peak"]))
    distances, margins = [], []
    for action in json.loads(row["actions"]):
        assert not env.event(env.s) and env.steps < env.limit
        x, y, z = env.step(action)[:3]
        for gx, gy, gz in env.gates:
            if x == gx and not env.event(env.s):
                distances.append(hypot(y - gy, z - gz))
                margins.append(min(env.half_width - abs(y - gy), env.half_height - abs(z - gz)))
    assert env.event(env.s) and env.outcome(env.s) == row["outcome"]
    assert env.steps == int(row["steps"]) and len(distances) == int(row["passed"])
    for key, values in (("distance", distances), ("margin", margins)):
        np.testing.assert_allclose(values, json.loads(row[key]), rtol=0, atol=1e-10)
    return distances, margins, env.event(env.s) == 1


def audit():
    path = Path(__file__).resolve().parents[1] / "navigation138" / "paired.csv"
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[row["mode"], float(row["peak"])]
            case = int(row["case"])
            assert case not in group
            group[case] = replay(row)
    for mode, cases in (("base", range(134001, 134009)), ("zero", range(134001, 134009)),
                        ("hybrid", range(135201, 135205))):
        for peak in (0, 0.30):
            group = groups[mode, peak]
            assert set(group) == set(cases)
            passes = [sum(len(d) >= i for d, _, _ in group.values()) for i in (1, 2, 3)]
            goals = sum(ok for _, _, ok in group.values())
            # 只比较实际穿过的第一道门，失败不填零。
            offsets = [d[0] for d, _, _ in group.values() if d]
            margins = [m[0] for _, m, _ in group.values() if m]
            print(mode, peak, passes, goals, round(mean(offsets), 5), round(mean(margins), 5))


if __name__ == "__main__":
    audit()

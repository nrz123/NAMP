"""R141 在完整 NAMP 中使用考虑滚转和下一门的七维状态与联合锚点。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from math import atan, exp
from pathlib import Path

import numpy as np

from experiments import flight_trials as trials
from experiments.credit import PAIRED
from experiments.flight_screen import reference
from scenarios.navigation import DroneGates

SOURCE = trials.ROOT / "navigation140/error/next/learner.json.gz"
GROUPS = ("tight", "gust")
CASES = range(141101, 141117)
TRAIN = ((141001, "gust"), (141002, "tight"), (141003, "gust"), (141004, "gust"))
PILOT = range(141051, 141054)
RETEST = range(141101, 141109)
CAPS = {"turn36": 36, "turn72": 72}


@lru_cache(maxsize=256)
def target(x, gates, origin):
    """用已知门位构造几何参考。前后各 0.25 秒的割线给出期望速度和滚转。"""
    y, z, _, _ = reference(x, gates, origin)
    left = reference(max(0, x - 0.5), gates, origin)
    right = reference(x + 0.5, gates, origin)
    # 一次控制前进 0.5 m。门间隔越短，同一位移对应的参考速度越大。
    vy, vz = (2 * (b - a) for a, b in zip(left[:2], right[:2]))
    ay = 16 * (right[0] - 2 * y + left[0])
    # 偏向下一段的横向斜率，避免在门上对所有换向都要求零速度。
    if any(x == g[0] for g in gates[:-1]):
        vy += 0.35 * (4 * (right[0] - y) - vy)
        vz += 0.25 * (4 * (right[1] - z) - vz)
    roll = min(0.48, max(-0.48, -atan(ay / 9.81)))
    return y, z, vy, vz, roll


class TurnTrial(trials.FlightTrial):
    def __init__(self, case, group):
        super().__init__(case, group)
        self.curve = partial(target, gates=self.gates, origin=tuple(self.s[:3]))

    def feat(self, state):
        """保留 x、滚转角和角速度。用约 0.12 秒的侧向加速度修正横向速度误差。"""
        x, y, z, angle, vy, vz, rate = state
        yr, zr, vyr, vzr, bank = self.curve(x)
        drift = vy - vyr - 1.2 * (angle - bank)
        return np.array([x, y - yr, z - zr, angle, drift, vz - vzr, rate])

    def feature_to_state(self, feature):
        x, dy, dz, angle, drift, dvz, rate = feature
        y, z, vy, vz, bank = self.curve(x)
        return np.array(
            [x, y + dy, z + dz, angle, vy + drift + 1.2 * (angle - bank), vz + dvz, rate]
        )

    def waypoint_reward(self, state):
        if self.event(state):
            return 0.0
        x, y, z, angle, vy, vz, rate = state
        yr, zr, vyr, vzr, bank = self.curve(x)
        # 位置峰值留在门中心。通过当前门后，下一段的位移、时间和姿态仍影响价值。
        turn = angle - bank
        speed = ((vy - vyr - 1.2 * turn) / 0.92) ** 2 + ((vz - vzr) / 1.0) ** 2
        pose = (turn / 0.48) ** 2 + (rate / 5.0) ** 2
        if any(x == g[0] for g in self.gates):
            peak = DroneGates.waypoint_reward(self, state)
            return peak * exp(-0.5 * (speed + pose))
        distance = ((y - yr) ** 2 + (z - zr) ** 2) / 0.45**2
        return 0.16 * exp(-0.5 * (distance + speed + pose))


def setup(case, group, name):
    if name == "error":
        return trials.setup(case, group, name)
    cap = CAPS[name]
    return TurnTrial(case, group), replace(
        PAIRED, support_penalty=0.005, budget=round(cap * 7 / 9), budget_cap=cap
    )


def schedule():
    # 预算试验和正式测试使用不同赛道。共享同一来源独立恢复权重和树。
    for case in PILOT:
        for name in CAPS:
            yield case, "gust", name
    for case in CASES:
        for group in GROUPS:
            for name in ("error", "turn36"):
                yield case, group, name


def train_stream(folder):
    """训练必须按回合顺序接力。只把完整回合作为下一次的起点。"""
    source = SOURCE
    for case, group in TRAIN:
        work = folder / str(case)
        outcome = trials.train(work, "turn36", case, group, source, factory=setup)
        source = work / "learner.json.gz"
        print(case, group, "train", outcome, flush=True)
    return source


def frozen(job):
    folder, case, group, name, after = job
    source = folder / str(TRAIN[-1][0]) / "learner.json.gz" if after else SOURCE
    row = trials.evaluate(case, group, name, source=source, factory=setup)
    prefix = "after" if after else name
    with (folder / f"{prefix}_{case}_{group}.json").open("x", encoding="utf-8") as f:
        json.dump(row, f, separators=(",", ":"), allow_nan=False)
    print(case, group, prefix, row["outcome"], flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stream = pool.submit(train_stream, folder)
        jobs = [(folder, *spec, False) for spec in schedule()]
        list(pool.map(frozen, jobs))
        stream.result()
        # 复测固定的前八个带扰动案例，测试数据始终不回写参数。
        list(pool.map(frozen, [(folder, i, "gust", "turn36", True) for i in RETEST]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.folder, args.workers)

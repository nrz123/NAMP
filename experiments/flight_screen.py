"""R139 无人机配置筛选。保留完整 NAMP，场景只提供状态表示和奖励。"""

import argparse
import csv
import json
from dataclasses import replace
from functools import lru_cache, partial
from math import exp, hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np

from experiments.credit import PAIRED
from namp import run_episode
from namp.planner import Planner
from namp.training import _save, training_session
from scenarios.navigation import DroneGates

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "navigation137/base.json.gz"
# 状态表示、锚点、粗层支持度惩罚、最细图点数上限。各组都使用完整的 PAIRED 规划。
SETTINGS = {
    "reference": ("raw", "gate", 0.1, 36),
    "gate": ("raw", "gate", 0.005, 18),
    "raw": ("raw", "corridor", 0.005, 18),
    "lead": ("lead", "corridor", 0.005, 18),
    "error": ("error", "corridor", 0.005, 18),
    "support": ("raw", "corridor", 0.1, 18),
    "compact": ("raw", "corridor", 0.005, 10),
}


@lru_cache(maxsize=256)
def reference(x, gates=DroneGates.gates, origin=(0, 0, 2)):
    # 将相邻门中心用三次曲线相连。最后一道门以后的锚点保持同一高度及横向位置。
    start = origin
    for end in gates:
        if x <= end[0]:
            length = end[0] - start[0]
            t = max(0.0, x - start[0]) / length
            f = t * t * (3 - 2 * t)
            speed = 12 * t * (1 - t) / length  # 纵向速度 2 m/s
            dy, dz = end[1] - start[1], end[2] - start[2]
            return start[1] + f * dy, start[2] + f * dz, speed * dy, speed * dz
        start = end
    return start[1], start[2], 0.0, 0.0


def transform(s, model, sign, curve=reference):
    # sign=1 为特征变换，-1 为逆变换。维数、物理状态和动力学均不变。
    x, y, z, angle, vy, vz, rate = s
    if model == "lead":
        y += sign * 0.35 * vy
        z += sign * 0.35 * vz
    elif model == "error":
        yr, zr, vyr, vzr = curve(x)
        y -= sign * yr
        z -= sign * zr
        vy -= sign * vyr
        vz -= sign * vzr
    return np.array([x, y, z, angle, vy, vz, rate])


def corridor(env, state):
    x, y, z, angle, vy, vz, rate = state
    if env.event(state):
        return 0.0
    yr, zr, vyr, vzr = env.curve(x)
    # 速度偏差大或滚转不稳定会降低奖励。门平面的峰值仍为 0.30。
    speed = ((vy - vyr) ** 2 + (vz - vzr) ** 2) / 1.15**2
    pose = (angle / 0.65) ** 2 + (rate / 5) ** 2
    if any(x == g[0] for g in env.gates):
        return DroneGates.waypoint_reward(env, state) * exp(-0.5 * (speed + pose))
    distance = ((y - yr) ** 2 + (z - zr) ** 2) / 0.42**2
    return 0.16 * exp(-0.5 * (distance + speed + pose))


def make(case, name, *, env=None, origin=(0, 0, 2)):
    """隔离运行每个候选，保持物理状态和原训练流的七维输入接口。"""
    model, anchors, support, cap = SETTINGS[name]
    if env is None:
        env = DroneGates(case)
    # 参考曲线和缓存都按当次布局及起点区分，随机门不复用固定赛道的坐标。
    env.curve = partial(reference, gates=env.gates, origin=origin)
    if model != "raw":
        env.feat = partial(transform, model=model, sign=1, curve=env.curve)
        env.feature_to_state = partial(transform, model=model, sign=-1, curve=env.curve)
    if anchors == "corridor":
        env.waypoint_reward = MethodType(corridor, env)
    cfg = replace(PAIRED, support_penalty=support, budget=round(cap * 7 / 9), budget_cap=cap)
    return env, cfg


def evaluate(case, name):
    env, cfg = make(case, name)
    planner = Planner(env, cfg)
    distances, margins, actions = [], [], []
    with TemporaryDirectory() as tmp, training_session(
        planner, Path(tmp) / "frozen.gz", source=SOURCE
    ) as (info, _):
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % cfg.window == 0:
                planner.branch += 1
            decision = planner.plan()
            planner.execute(decision)
            actions.append(list(decision.action))
            x, y, z = env.s[:3]
            for gx, gy, gz in env.gates:
                if x == gx and not env.event(env.s):
                    distances.append(hypot(y - gy, z - gz))
                    margins.append(min(env.half_width - abs(y - gy), env.half_height - abs(z - gz)))
        visits = sum(float(n.visits.sum()) for n in planner.tree.values())
        if not info["loaded"] or planner.C.updates or visits != info["before"]["visits"]:
            raise RuntimeError("expected a frozen learner restored from the source checkpoint")
    return dict(
        name=name,
        case=case,
        peak=env.gate_anchor_peak,
        steps=env.steps,
        outcome=env.outcome(env.s),
        passed=len(distances),
        distance=json.dumps(distances),
        margin=json.dumps(margins),
        actions=json.dumps(actions),
        source=info["before"]["state_sha256"],
    )


def train_case(case, name, folder, source=SOURCE):
    """单独续训一个初态。下一回合指定此处保存的 learner.json.gz 作为来源。"""
    env, cfg = make(case, name)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    row = run_episode(env, folder / "learner.json.gz", cfg, source=source)
    row.update(case=case, name=name, outcome=env.outcome(env.s))
    _save(folder / "episode.json.gz", row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=[134001, 134002])
    parser.add_argument("--names", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for case in args.cases:
            for name in args.names:
                row = evaluate(case, name)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(case, name, row["passed"], row["outcome"], flush=True)

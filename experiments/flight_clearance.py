"""R142 在长通道中用完整 NAMP 规划。半径用于预测与执行，扰动仅施加于执行端。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from math import cos, exp, hypot, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from experiments import flight_trials as trials
from experiments.credit import PAIRED
from experiments.flight_turns import TurnTrial, target
from namp.environment import Environment
from scenarios.navigation import DroneGates

SOURCE = trials.ROOT / "navigation141/141004/learner.json.gz"
CASES = range(142101, 142155)
TRAIN = range(142001, 142010)
CONTROL = CASES[:9]
RETEST = CASES[:6]
LAG_CASES = range(142121, 142133)
RADIUS = 0.10
HALF = 0.46
BUFFER = 0.08
SETTINGS = ("turn36", "clear36", "lag36", "buffer36")


def course(case):
    """按种子轮换 6、8、10 道门。门位和扰动使用与初态独立的随机数流。"""
    # 每个百号段的第一个种子从六门开始。
    count = int(group_of(case))
    rng = np.random.default_rng([case, 1])
    sy, sz = rng.choice([-1, 1], 2)
    gates = []
    for i in range(count):
        x = 2 * (i + 1) + 0.5 * int(rng.integers(2))
        y = sy * rng.uniform(0.43, 0.87)
        z = 2 + sz * rng.uniform(0.27, 0.63)
        gates.append((x, y, z))
        sy *= -1
        if rng.random() < 0.8:
            sz *= -1
    return tuple(gates)


def sphere_margin(a, b, gate, radius=RADIUS):
    """球心在物理子步内做线性插值。求与零厚度矩形门框各边的最小横截面余量。"""
    gx, gy, gz = gate
    lo, hi = max(-radius, a[0] - gx), min(radius, b[0] - gx)
    if lo > hi:
        return None
    gap = HALF
    for axis, center in ((1, gy), (2, gz)):
        slope = (b[axis] - a[axis]) / (b[0] - a[0])
        base = a[axis] - center + slope * (gx - a[0])
        for sign in (-1, 1):
            # 最大化有向偏移加球体在该平面的截面半径，驻点截到当前子步。
            t = min(hi, max(lo, sign * radius * slope / hypot(1, slope)))
            reach = sign * (base + slope * t) + sqrt(max(0.0, radius**2 - t**2))
            gap = min(gap, HALF - reach)
    return float(gap)


class ClearanceTrial(TurnTrial):
    half_width = half_height = HALF

    def __init__(self, case, name):
        self.name = name
        self.gates = course(case)
        self.finish = self.gates[-1][0] + 1.5
        self.limit = int(2 * self.finish)
        self.planes = {x: (y, z) for x, y, z in self.gates}
        # 复用七维状态、代表动作与训练接口。原版的固定 20 步风场不适用于长通道。
        DroneGates.__init__(self, case)
        self.curve = partial(target, gates=self.gates, origin=tuple(self.s[:3]))
        rng = np.random.default_rng([case, 2])
        self.mass = float(rng.uniform(0.96, 1.04))
        self.gains = rng.uniform([0.94, 0.90], [1.06, 1.10])
        self.bias = rng.uniform([-0.45, -0.15], [0.45, 0.15])
        self.wind = self.bias + rng.uniform(
            [-1, -0.6], [1, 0.6], size=((self.limit + 1) // 2, 2)
        )
        # 确保预测端缓存的 model 始终使用标称质量和惯量。
        self.plant = mj.MjModel.from_xml_string(self.xml)
        self.plant.body_mass[1] *= self.mass
        self.plant.body_inertia[1] *= self.mass
        self.actual = mj.MjData(self.plant)
        mj.mj_setConst(self.plant, self.actual)
        self.previous = (9.81, 0.0)
        self.executing = False
        self.contact = None
        self.margins = {}
        self.boundary_gap = float("inf")

    def description(self):
        return dict(
            case=self.seed,
            group=str(len(self.gates)),
            initial=self.s.tolist(),
            gates=self.gates,
            finish=self.finish,
            radius=RADIUS,
            half_width=HALF,
            half_height=HALF,
            gains=self.gains.tolist(),
            mass=self.mass,
            bias=self.bias.tolist(),
            wind=self.wind.tolist(),
            delay=0.05,
        )

    def track(self, a, b):
        # 外边界是凸集，每段检查两端即可。滚转限制沿用原场景。
        self.boundary_gap = min(
            self.boundary_gap,
            2 - abs(b[1]) - RADIUS,
            b[2] - 0.25 - RADIUS,
            3.75 - b[2] - RADIUS,
        )
        if self.boundary_gap <= 1e-12 or abs(b[3]) >= 1.1:
            self.contact = "boundary"
            return
        for i, gate in enumerate(self.gates):
            gap = sphere_margin(a, b, gate)
            if gap is not None:
                self.margins[i] = min(self.margins.get(i, HALF), gap)
                if gap <= 1e-12:
                    self.contact = "gate"
                    return

    def step(self, action):
        self.executing = True
        try:
            return Environment.step(self, action)
        finally:
            self.executing = False

    def predict_delay(self, q, v, control):
        """标称模型只知道延迟时长，不读取实际质量、增益或风力。"""
        data = self.data
        mj.mj_resetData(self.model, data)
        data.qpos[:] = q
        data.qvel[:] = v
        if q[0] == self.s[0]:
            # 当前纵向位置的试算可使用已下发的控制指令。
            data.ctrl[:] = self.previous
        else:
            # 未来格点没有唯一的上一指令。按维持高度方向速度与滚转角速度估算。
            data.ctrl[:] = ((9.81 + 0.4 * v[2]) / max(0.7, cos(q[3])), 0.12 * v[3])
        mj.mj_step(self.model, data)
        data.ctrl[:] = control
        mj.mj_step(self.model, data, nstep=self.substeps - 1)
        return data.qpos, data.qvel

    def integrate(self, q, v, control):
        if not self.executing:
            if self.name == "lag36":
                return self.predict_delay(q, v, control)
            return DroneGates.integrate(self, q, v, control)
        data = self.actual
        mj.mj_resetData(self.plant, data)
        data.qpos[:] = q
        data.qvel[:] = v
        data.qfrc_applied[1:3] = self.wind[self.steps // 2]
        for j in range(self.substeps):
            # 先保持上一指令 50 ms，其余四个子步使用新指令。影子分支有独立的指令历史。
            data.ctrl[:] = self.gains * (self.previous if j == 0 else control)
            before = data.qpos.copy()
            mj.mj_step(self.plant, data)
            if self.contact is None:
                self.track(before, data.qpos)
        self.previous = tuple(control)
        return data.qpos, data.qvel

    def outcome(self, state):
        x, y, z, angle = state[:4]
        if self.contact and x == self.s[0]:
            return self.contact
        if abs(y) >= 2 - RADIUS or not 0.25 + RADIUS < z < 3.75 - RADIUS or abs(angle) >= 1.1:
            return "boundary"
        if x in self.planes:
            gy, gz = self.planes[x]
            if max(abs(y - gy), abs(z - gz)) >= HALF - RADIUS - 1e-12:
                return "gate"
        return "goal" if x >= self.finish else "running"

    def score(self, state):
        # 反馈进度按这条赛道的实际全长归一化。
        if event := self.event(state):
            return event
        progress = state[0] / self.finish
        return progress + (1 - progress) * self.waypoint_reward(state)

    def search_context(self, state):
        x, y, z, roll, vy, vz, rate = state
        gx, gy, gz = next(
            (g for g in self.gates if g[0] > x), (self.finish, *self.gates[-1][1:])
        )
        return (gx - x) / 3, gy - y, gz - z, roll, vy, vz, rate

    def waypoint_reward(self, state):
        reward = super().waypoint_reward(state)
        if not reward or self.name == "turn36":
            return reward
        x, y, z, roll, vy, vz, _ = state
        if self.name == "buffer36":
            if x not in self.planes:
                return reward
            # 速度在过门瞬间作线性近似。斜穿会增大在门墙上需要的投影范围。
            gy, gz = self.planes[x]
            gap = HALF - max(
                abs(y - gy) + RADIUS * hypot(1, vy / 2),
                abs(z - gz) + RADIUS * hypot(1, vz / 2),
            )
            # 只在最后 8 cm 附近降低奖励。宽裕区域保留原来的换向偏好。
            u = min(1.0, max(0.0, gap / BUFFER))
            return reward * u * (2 - u)
        if x in self.planes:
            gy, gz = self.planes[x]
            # 用球心至边界的剩余空间重标定门中心奖励，越靠近有效边界衰减越快。
            offset = max(abs(y - gy), abs(z - gz)) / (HALF - RADIUS)
            return reward * max(0.0, 1 - offset**2)
        if x + 0.5 in self.planes:
            gy, gz = self.planes[x + 0.5]
            # 门前一步估算惯性偏移，横向加速度按小角近似。预留额外 8 cm。
            dt = 0.25
            predicted_y = y + dt * vy - 0.5 * 9.81 * dt**2 * roll
            miss = max(abs(predicted_y - gy), abs(z + dt * vz - gz))
            excess = max(0.0, miss - (HALF - RADIUS - BUFFER))
            return reward * exp(-0.5 * (excess / 0.15) ** 2)
        return reward


def setup(case, group, name):
    if name not in SETTINGS:
        raise ValueError(name)
    env = ClearanceTrial(case, name)
    if str(len(env.gates)) != group:
        raise ValueError(group)
    return env, replace(PAIRED, support_penalty=0.005, budget=28, budget_cap=36)


def group_of(case):
    return ("6", "8", "10")[((case - 1) % 100) % 3]


def train_stream(folder):
    """从上一份完结存档继续。中途退出时，临时子目录不作为训练来源。"""
    source = SOURCE
    for case in TRAIN:
        work = folder / str(case)
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "run"
            result = trials.train(path, "clear36", case, group_of(case), source, factory=setup)
            path.rename(work)
        source = work / "learner.json.gz"
        print(case, "train", result, flush=True)
    return source


def frozen(folder, case, arm):
    """每条正式轨迹独立恢复固定参数。复测单独读取最后一个训练回合。"""
    if arm not in (*SETTINGS, "after"):
        raise ValueError(arm)
    source = folder / str(TRAIN[-1]) / "learner.json.gz" if arm == "after" else SOURCE
    name = "clear36" if arm == "after" else arm
    row = trials.evaluate(case, group_of(case), name, factory=setup, source=source)
    path = folder / f"{arm}_{case}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(row, f, separators=(",", ":"), allow_nan=False)
    print(case, arm, row["outcome"], len(row["steps"]), flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        training = pool.submit(train_stream, folder)
        jobs = []
        for case in CASES:
            jobs.append(pool.submit(frozen, folder, case, "clear36"))
            if case in CONTROL:
                jobs.append(pool.submit(frozen, folder, case, "turn36"))
                jobs.append(pool.submit(frozen, folder, case, "buffer36"))
            if case in LAG_CASES:
                jobs.append(pool.submit(frozen, folder, case, "lag36"))
        for job in jobs:
            job.result()
        training.result()
        for job in [pool.submit(frozen, folder, i, "after") for i in RETEST]:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.folder, args.workers)

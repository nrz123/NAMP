"""R140 在随机赛道上用完整 NAMP 评测和续训，两组共享 R139 起始快照。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from experiments.flight_screen import ROOT, make
from namp import run_episode
from namp.planner import Planner
from namp.training import _save, training_session
from scenarios.navigation import DroneGates

SOURCE = ROOT / "navigation139/compact/learner.json.gz"
GROUPS = ("wide", "random", "tight", "gust")
NAMES = ("compact", "error")
CASES = range(140101, 140109)
TRAIN = 140001
NEXT = 140002


def layout(seed, count):
    # x 是固定步长 0.5 m 的整数倍，门一定落在实际判定时刻。
    rng = np.random.default_rng([seed, 1])
    if count == 3:
        xs = (2.5, 5.5, 8.5) + rng.integers(-1, 2, size=3) * 0.5
    else:
        xs = (2, 4, 6, 8) + rng.integers(0, 2, size=4) * 0.5
    sy, sz = rng.choice([-1, 1], 2)
    gates = []
    for i, x in enumerate(xs):
        side = (-1) ** i
        y = sy * side * rng.uniform(0.43, 0.87)
        z = 2 + sz * side * rng.uniform(0.27, 0.63)
        gates.append((float(x), float(y), float(z)))
    return tuple(gates)


class FlightTrial(DroneGates):
    """物理任务和学习接口沿用 DroneGates。独立保存场景参数及各组学习文件。"""

    def __init__(self, seed, group):
        if group not in GROUPS:
            raise ValueError(group)
        self.group = group
        tight = group in ("tight", "gust")
        if group != "wide":
            self.gates = layout(seed, 4 if tight else 3)
        if tight:
            self.half_height = self.half_width = 0.46
        # 执行端独立抽取增益偏差和阵风。每两步换一次风，按真实步编号索引。
        rng = np.random.default_rng([seed, 2])
        self.gains = rng.uniform([0.95, 0.92], [1.05, 1.08])
        self.wind = rng.uniform([-0.8, -0.5], [0.8, 0.5], size=(10, 2))
        self.disturbed_step = False
        super().__init__(seed)

    def training_identity(self):
        # 有意跨布局迁移同一无人机的旧学习参数，状态与动作维数和引擎版本仍须匹配。
        return dict(super().training_identity(), task=DroneGates.__name__)

    def initial(self, rng):
        bounds = np.array([0.6, 0.55, 0.15, 0.5, 0.4, 0.45])
        sample = rng.uniform(-bounds, bounds)
        sample[1] += 2
        return (0.0, *sample)

    def step(self, action):
        self.disturbed_step = self.group == "gust"
        try:
            return super().step(action)
        finally:
            self.disturbed_step = False

    def integrate(self, q, v, control):
        if not self.disturbed_step:
            return super().integrate(q, v, control)
        data = self.data
        mj.mj_resetData(self.model, data)
        data.qpos[:] = q
        data.qvel[:] = v
        data.ctrl[:] = self.gains * control
        data.qfrc_applied[1:3] = self.wind[self.steps // 2]
        mj.mj_step(self.model, data, nstep=self.substeps)
        return data.qpos, data.qvel

    def description(self):
        gust = self.group == "gust"
        return dict(
            group=self.group,
            case=self.seed,
            initial=self.s.tolist(),
            gates=self.gates,
            half_width=self.half_width,
            half_height=self.half_height,
            gains=self.gains.tolist() if gust else [1, 1],
            wind=self.wind.tolist() if gust else [],
        )


def setup(case, group, name):
    env = FlightTrial(case, group)
    return make(case, name, env=env, origin=tuple(env.s[:3]))


def evaluate(case, group, name, *, factory=setup, source=SOURCE):
    env, cfg = factory(case, group, name)
    result = env.description()
    planner = Planner(env, cfg)
    steps = []
    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "frozen.gz", source=source) as (info, _),
    ):
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % cfg.window == 0:
                planner.branch += 1
            d = planner.plan()
            planner.execute(d)
            steps.append(
                dict(
                    action=list(map(float, d.action)),
                    state=env.s.tolist(),
                    scales=d.passes[0]["path"],
                    iterations=len(d.passes),
                )
            )
        visits = sum(float(n.visits.sum()) for n in planner.tree.values())
        if not info["loaded"] or planner.C.updates or visits != info["before"]["visits"]:
            raise RuntimeError("expected unchanged training statistics")
    result.update(
        name=name,
        source=info["before"]["state_sha256"],
        steps=steps,
        outcome=env.outcome(env.s),
        calls=env.calls - env.steps,
    )
    return result


def train(folder, name, case=TRAIN, group="gust", source=SOURCE, *, factory=setup):
    env, cfg = factory(case, group, name)
    folder.mkdir(parents=True, exist_ok=False)
    spec = env.description()
    row = run_episode(env, folder / "learner.json.gz", cfg, source=source)
    row.update(spec, name=name, outcome=env.outcome(env.s))
    _save(folder / "episode.json.gz", row)
    return row["outcome"]


def job(args):
    folder, case, group, name = args
    if group == "train":
        first = folder / name
        outcome = train(first, name)
        print(group, case, name, outcome, flush=True)
        case = NEXT
        outcome = train(first / "next", name, NEXT, "random", first / "learner.json.gz")
    else:
        row = evaluate(case, group, name)
        outcome = row["outcome"]
        path = folder / f"{group}_{case}_{name}.json"
        with path.open("x", encoding="utf-8") as f:
            json.dump(row, f, separators=(",", ":"), allow_nan=False)
    print(group, case, name, outcome, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    jobs = [(args.folder, TRAIN, "train", name) for name in NAMES]
    jobs.extend(
        (args.folder, case, group, name)
        for case in CASES
        for group in reversed(GROUPS)
        for name in reversed(NAMES)
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, jobs))

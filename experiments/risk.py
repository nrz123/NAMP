"""R154 统一参数、双流续训。新环境只替换兼容学习器的场景身份。"""

import argparse
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.adaptive import ARCHIVE as PREVIOUS
from experiments.adaptive import CFG as ORIGINAL
from experiments.adaptive import TASKS as OLD
from experiments.diverse import _save, migrate, read
from namp import RiskConfig, run_episode
from namp.planner import Planner
from namp.training import _summary, training_session
from scenarios.delayed import Flood, Wheel

ARCHIVE = PREVIOUS.parent / "portability154"
TASKS = dict(
    OLD, flood=(partial(Flood, calibrate=True),), wheel=(partial(Wheel, calibrate=True),)
)
SOURCES = {"flood": "production", "wheel": "following"}
TEST = range(154101, 154109)
STREAMS = {"a": range(154001, 154007), "b": range(154021, 154027)}
REPLAY = {"heat": (152112,), "following": (152110, 152113, 153105)}
METHODS = {
    "original": ("a", "start"),
    "before": ("a", "start"),
    "a": ("a", "learner"),
    "b": ("b", "learner"),
}


def cases(task):
    return (*TEST, *REPLAY.get(task, ()))


def donor(task, group):
    return PREVIOUS / group / SOURCES.get(task, task) / "learner.json.gz"


def transfer(task, group):
    path = donor(task, group)
    if task not in SOURCES:
        return read(path)
    return migrate(path, OLD[SOURCES[task]][0](153001), TASKS[task][0](154001))


CFG = RiskConfig(**asdict(ORIGINAL))


def configuration(phase):
    # 只有同起点的旧算法对照使用 R153，训练及其余冻结组共享一份不可变配置。
    return ORIGINAL if phase == "original" else CFG


def train(root, t, g):
    """每条流仅第一回合读取起点。之后按窗口恢复同一个临时工作存档。"""
    if (root / "learner.json.gz").exists():
        raise FileExistsError("Use a new experiment directory to preserve trained weights")
    logs = []
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "learner.json.gz"
        for c in STREAMS[g]:
            r = run_episode(
                TASKS[t][0](c), target, configuration(g), source=root / "start.json.gz"
            )
            assert r["training"]["loaded"]
            logs.append(r)
            print("train", g, t, c, r["steps"], flush=True)
        _save(root / "train.json.gz", logs)
        _save(root / "learner.json.gz", read(target))


def frozen(t, c, phase, source):
    """每例恢复指定快照，允许本回合重建价值表。评测不结算训练窗口。"""
    env = TASKS[t][0](c)
    cfg = configuration(phase)
    p = Planner(env, cfg)
    path = []

    def observe(levels, graph, stage):
        if graph is levels[0] and stage == "0":
            observe.graph = graph

    p.observe_backup = observe
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and info["before"] == _summary(read(source))
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % cfg.window == 0:
                p.branch += 1
            d = p.plan()
            paths = [s["path"] for s in d.passes]
            assert all(s["search"] and s["priors"] == len(s["path"]) for s in d.passes)
            assert len(d.credits) == sum(map(len, paths))
            graph = observe.graph
            # 与执行入口对齐。先保留含缺值扣分的代表动作 Q，再分别审计风险扣分和校准。
            raw = graph.scores(graph.root)[: len(p.actions)] - p.layer_decay * np.asarray(
                d.passes[-1]["missing"][: len(p.actions)]
            )
            p.execute(d)
            path.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    paths=paths,
                    raw=raw.tolist(),
                    score=[q for _, q in d.candidates[: len(p.actions)]],
                    risk=d.verification.get("risk"),
                )
            )
        assert not p.C.updates
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    return dict(
        task=t,
        phase=phase,
        case=c,
        source=info["before"]["state_sha256"],
        path=path,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, t, phase, c = spec
    if phase == "train":
        return train(folder / c / t, t, c)
    g, name = METHODS[phase]
    root = folder / g / t
    r = frozen(t, c, phase, root / f"{name}.json.gz")
    _save(root / f"{phase}_{c}.json.gz", r)
    print(phase, t, c, len(r["path"]), flush=True)


def run(folder, workers, part):
    if part in ("all", "original"):
        for t in TASKS:
            for g in STREAMS:
                path = folder / g / t
                path.mkdir(parents=True, exist_ok=False)
                _save(path / "start.json.gz", transfer(t, g))
    with get_context("spawn").Pool(workers, maxtasksperchild=40) as pool:

        def evaluate(phase):
            return [(folder, t, phase, c) for t in TASKS for c in cases(t)]

        if part in ("all", "original"):
            list(pool.imap_unordered(job, evaluate("original")))
        if part in ("all", "risk"):
            training = [(folder, t, "train", g) for g in STREAMS for t in TASKS]
            list(pool.imap_unordered(job, training + evaluate("before")))
            list(pool.imap_unordered(job, evaluate("a") + evaluate("b")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", choices=("all", "original", "risk"), default="all")
    args = parser.parse_args()
    run(args.folder, args.workers, args.part)

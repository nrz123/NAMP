"""R145 在原 Inertia2D 地图上选取六步局部任务。只改变取样初态和执行期限。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.continuation import read
from experiments.navigation import ARCHIVE as PREVIOUS
from namp import FixedConfig as Config
from namp import run_episode
from namp.planner import Planner
from namp.training import _digest, _save, _summary, training_session
from scenarios.navigation import Inertia2D

SOURCE = PREVIOUS / "plane.json.gz"
ARCHIVE = PREVIOUS.parent / "navigation145"
H = 6
TRAIN = range(145001, 145007)
CASES = range(145101, 145149)
GROUPS = ("approach", "flank", "brake")
FULL = Config(
    depth=H,
    max_scales=4,
    root_extra_iterations=10,
    verify_unknown=True,
    independent_interp=True,
    paired_feedback=True,
)
CONFIGS = dict(
    full=FULL, single=replace(FULL, max_scales=1), large=replace(FULL, budget=28, budget_cap=36)
)


def group(case):
    return GROUPS[((case - 1) % 100) % 3]


def environment(case):
    env = Inertia2D(case)
    env.limit = H
    rng = np.random.default_rng([case, 145])
    if group(case) == "approach":
        ranges = [(3.68, 4.34), (-0.85, 1.52), (1.2, 2.2), (-0.8, 0.8)]
    elif group(case) == "flank":
        ranges = [(4.75, 5.70), (0.86, 1.45), (1.2, 2.6), (-0.95, 0.95)]
    else:
        ranges = [(6.15, 7.14), (-1.28, 1.28), (1.3, 2.9), (-1.1, 1.1)]
    env.s = np.array([rng.uniform(lo, hi) for lo, hi in ranges])
    if group(case) == "flank":
        env.s[1] = 0.42 + rng.choice([-1, 1]) * env.s[1]
    assert not env.event(env.s)
    return env


def train(folder):
    """每个完整回合单独提交。只读旧存档，训练集与评测集完全分开。"""
    source = SOURCE
    for case in TRAIN:
        target = folder / str(case)
        if not target.exists():
            with TemporaryDirectory(dir=folder) as tmp:
                work = Path(tmp) / "run"
                env = environment(case)
                result = run_episode(env, work / "learner.json.gz", FULL, source=source)
                _save(work / "episode.json.gz", result)
                work.rename(target)
        record = read(target / "episode.json.gz")
        assert record["training"]["before"] == _summary(read(source))
        source = target / "learner.json.gz"
        end = _summary(read(source))
        assert record["training"]["after"] == end
        print(
            case, record["steps"], record["event"], end["c_updates"], end["visits"], flush=True
        )
    return source


def evaluate(case, arm, source, *, extend=False):
    return rollout(
        environment(case), CONFIGS[arm], arm, source, first_only=arm == "large" and not extend
    )


def rollout(env, cfg, arm, source, *, first_only=False, frame_limit=None):
    """每个评测回合从同一只读快照恢复，允许场景单独设定中间奖励。"""
    case = env.seed
    initial = env.s.tolist()
    p = Planner(env, cfg)
    if frame_limit is not None:
        # 仅在登记首个状态之前限制格长，沿用自适应格长较小的维度和原坐标原点。
        frame = p.boundary.frame
        p.boundary.frame = replace(frame, h=np.minimum(frame.h, frame_limit))
    steps = []
    calls = 0
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "check.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and info["before"] == _summary(read(source))
        while env.steps < H and not env.event(env.s):
            if env.steps % cfg.window == 0:
                p.branch += 1
            d = p.plan()
            path = d.passes[0]["path"]
            assert len(d.credits) == len(path) and len(path) <= cfg.max_scales - 1
            assert bool(path) == (cfg.max_scales > 1)
            assert all(
                v["path"] == path and v["search"] == (i == 0) for i, v in enumerate(d.passes)
            )
            total = env.calls - env.steps
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    calls=total - calls,
                    candidates=d.candidates,
                    missing=d.passes[-1]["missing"],
                    path=path,
                    iterations=len(d.passes),
                    verify=d.verification,
                )
            )
            calls = total
            if first_only:  # 仅增加首决策的格点预算，另两组执行完整闭环。
                break
        assert not p.C.updates
        assert sum(float(t.visits.sum()) for t in p.tree.values()) == info["before"]["visits"]
    return dict(
        case=case,
        arm=arm,
        source=info["before"]["state_sha256"],
        initial=initial,
        steps=steps,
        outcome=env.outcome(env.s),
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, case, name = spec
    extend = name == "follow"
    arm = "large" if extend else name
    path = folder / f"{name}_{case}.json.gz"
    source = folder / str(TRAIN[-1]) / "learner.json.gz"
    if path.exists():
        r = read(path)
        assert r["source"] == _digest(read(source)) and (r["case"], r["arm"]) == (case, arm)
        return
    r = evaluate(case, arm, source, extend=extend)
    _save(path, r)
    print(case, arm, len(r["steps"]), r["outcome"], r["steps"][0]["calls"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--extend", action="store_true", help="补充运行大预算完整闭环")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    train(args.folder)
    if not args.train_only:
        arms = ("follow",) if args.extend else CONFIGS
        jobs = [(args.folder, i, a) for i in CASES for a in arms]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
            list(pool.imap_unordered(job, jobs, chunksize=1))

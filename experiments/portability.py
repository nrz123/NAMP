"""R147 四种环境共用一个完整规划配置。只变环境适配器与兼容存档。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.continuation import read
from experiments.flight_comparison import SOURCE as FLIGHT
from experiments.flight_turns import TurnTrial
from experiments.inertia_lane import SOURCE as PLANE
from experiments.inertia_lane import setup
from namp import FixedConfig as Config
from namp import run_episode
from namp.planner import Planner
from namp.training import _save, _summary, training_session
from scenarios.run import ROOT
from scenarios.tanks import Dual, PeakTank

ARCHIVE = ROOT / "portability147"
TANKS = ROOT / "paired131/check/models"
TASKS = {
    "peak": (PeakTank, TANKS / "single/main.json.gz"),
    "dual": (Dual, TANKS / "regular/main.json.gz"),
    "plane": (lambda case: setup(case, "lane"), PLANE),
    "drone": (lambda case: TurnTrial(case, "gust"), FLIGHT),
}
TRAIN = range(147001, 147004)
TEST = range(147101, 147113)
CFG = Config(
    depth=12,
    max_scales=4,
    root_extra_iterations=4,
    samples=2,
    sample_cap=4,
    budget=8,
    budget_cap=10,
    support_penalty=0.005,
    verify_unknown=True,
    independent_interp=True,
    paired_feedback=True,
)


def origin(folder, task, phase):
    return (
        TASKS[task][1]
        if phase == "before"
        else folder / task / str(TRAIN[-1]) / "learner.json.gz"
    )


def train(folder, task):
    make, source = TASKS[task]
    parent = folder / task
    parent.mkdir(exist_ok=True, parents=True)
    for case in TRAIN:
        target = parent / str(case)
        if not target.exists():
            with TemporaryDirectory(dir=parent) as tmp:
                work = Path(tmp) / "run"
                log = run_episode(make(case), work / "learner.json.gz", CFG, source=source)
                _save(work / "episode.json.gz", log)
                work.rename(target)
        record = read(target / "episode.json.gz")
        assert record["training"]["before"] == _summary(read(source))
        source = target / "learner.json.gz"
        assert record["training"]["after"] == _summary(read(source))
        print(task, case, record["steps"], record["event"], flush=True)


def evaluate(folder, task, phase, case):
    env = TASKS[task][0](case)
    source = origin(folder, task, phase)
    return frozen(env, source, task, phase, case)


def frozen(env, source, task, phase, case):
    """按 R147 的统一参数和轨迹格式评估一份只读存档。"""
    p = Planner(env, CFG)
    path = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and info["before"] == _summary(read(source))
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % CFG.window == 0:
                p.branch += 1
            d = p.plan()
            scales = d.passes[0]["path"]
            assert scales and all(
                s["path"] == scales and s["search"] == (i == 0) for i, s in enumerate(d.passes)
            )
            p.execute(d)
            path.append(
                dict(
                    action=d.action, state=env.s.tolist(), path=scales, iterations=len(d.passes)
                )
            )
        assert not p.C.updates
        assert sum(float(t.visits.sum()) for t in p.tree.values()) == info["before"]["visits"]
    return dict(
        task=task,
        case=case,
        phase=phase,
        source=info["before"]["state_sha256"],
        path=path,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
        precision=p.h.tolist(),
    )


def job(spec):
    folder, task, phase, case = spec
    if phase == "train":
        train(folder, task)
        return
    path = folder / f"{task}_{phase}_{case}.json.gz"
    if not path.exists():
        r = evaluate(*spec)
        _save(path, r)
        print(task, phase, case, len(r["path"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
        # 训练流内部串行。旧快照只读，可同时进行续训前评测。
        for phase in ("before", "after"):
            jobs = [(args.folder, t, "train", None) for t in TASKS] if phase == "before" else []
            jobs.extend((args.folder, t, phase, c) for c in TEST for t in TASKS)
            list(pool.imap_unordered(job, jobs, chunksize=1))

"""R161。相同初始网络和搜索树，比较原反馈与复测反馈。评测阶段两者都冻结。"""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diverse import _save
from experiments.ranking import ARCHIVE as PRIOR
from experiments.ranking import CFG as ORIGINAL
from experiments.ranking import TASKS
from namp import ReliableConfig, run_episode
from namp.planner import Planner
from namp.training import training_session
from namp.trajectory import stage

ARCHIVE = PRIOR.parent / "portability161"
CFG = ReliableConfig(**asdict(ORIGINAL))
TRAIN = {"a": range(161001, 161005), "b": range(161021, 161025)}
TEST = range(161101, 161107)
ARMS = {"original": ORIGINAL, "reliable": CFG}
PHASES = ("before", *ARMS)


def source(folder, t, g, phase):
    parent = PRIOR if phase == "before" else folder / phase
    return parent / g / t / "learner.json.gz"


def train(folder, t, g, arm):
    start = source(folder, t, g, "before")
    target = source(folder, t, g, arm)
    target.parent.mkdir(parents=True, exist_ok=False)
    logs = []
    for case in TRAIN[g]:
        row = run_episode(TASKS[t][0](case), target, ARMS[arm], source=start)
        assert row["training"]["loaded"]
        logs.append(row)
        w = row["windows"][0]
        print(arm, g, t, case, row["steps"], len(w["pairs"]), len(w["updates"]), flush=True)
    _save(target.parent / "train.json.gz", logs)


def evaluate(folder, t, g, phase, case):
    env = TASKS[t][0](case)
    p = Planner(env, CFG)
    steps = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=source(folder, t, g, phase)) as (
            info,
            _,
        ),
    ):
        p.branch += 1
        while env.steps < env.limit and not env.event(env.s):
            d = p.plan()
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=[r["path"] for r in d.passes],
                )
            )
        assert not p.C.updates and not p.explore
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    return dict(
        task=t,
        stream=g,
        case=case,
        phase=phase,
        source=info["before"]["state_sha256"],
        steps=steps,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, t, g, phase, c = spec
    if c is None:
        return train(folder, t, g, phase)
    log = evaluate(folder, t, g, phase, c)
    _save(folder / f"{phase}_{g}_{t}_{c}.json.gz", log)
    print("test", phase, g, t, c, len(log["steps"]), flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    _save(folder / "config.json.gz", asdict(CFG))
    groups = [
        (t, g)
        for t in ("servo", "pendulum", "cascade", "drift", "thermal", "buffer")
        for g in TRAIN
    ]
    jobs = [(folder, t, g, arm, None) for arm in reversed(ARMS) for t, g in groups]
    jobs.extend((folder, t, g, "before", c) for c in TEST for t, g in groups)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))
        post = [(folder, t, g, arm, c) for c in TEST for t, g in groups for arm in ARMS]
        list(pool.imap_unordered(job, post))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    run(args.folder, args.workers)

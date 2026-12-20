"""R148 跨任务迁移。每条新流从 R147 的同维、同代表动作存档复制一次。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.portability import ARCHIVE as PREVIOUS
from experiments.portability import CFG, frozen, read
from experiments.portability import TASKS as OLD
from namp import run_episode
from namp.planner import Planner
from namp.training import _identity, _save, _summary
from scenarios.diverse import Arm, Balance, Battery, Climate, Inventory

ARCHIVE = PREVIOUS.parent / "portability148"
TASKS = dict(
    balance=(Balance, "peak"),
    arm=(Arm, "plane"),
    climate=(Climate, "dual"),
    battery=(Battery, "dual"),
    inventory=(Inventory, "dual"),
)
TRAIN = range(148001, 148006)
TEST = range(148101, 148117)


def donor(task):
    return PREVIOUS / TASKS[task][1] / "147003/learner.json.gz"


def transfer(task):
    """跨任务只迁移搜索经验。验证源身份和全部形状约束，目标存档使用真实任务名。"""
    make, old = TASKS[task]
    return migrate(donor(task), OLD[old][0](147003), make(TRAIN.start))


def migrate(path, old_env, new_env):
    state = read(path)
    original = _identity(Planner(old_env, CFG))
    target = _identity(Planner(new_env, CFG))
    if state["identity"] != original:
        raise ValueError("unexpected source identity")
    for key in ("actions", "dim", "revision", "window", "max_exp", "use_b"):
        if target[key] != original[key]:
            raise ValueError(f"incompatible transfer: {key}")
    return dict(state, identity=target)


def train(folder, task, make, cases):
    parent = folder / task
    source = parent / "start.json.gz"
    logs = []
    with TemporaryDirectory(dir=parent) as tmp:
        target = Path(tmp) / "learner.json.gz"
        for case in cases:
            env = make(case)
            r = run_episode(env, target, CFG, source=source)
            assert r["training"]["loaded"]
            logs.append(r)
            print(task, "train", case, r["steps"], r["event"], flush=True)
        _save(parent / "train.json.gz", logs)
        _save(parent / "learner.json.gz", read(target))


def source_of(folder, task, phase):
    return folder / task / ("start.json.gz" if phase == "before" else "learner.json.gz")


def job(spec):
    folder, task, make, phase, case = spec
    if phase == "train":
        return train(folder, task, make, case)
    source = source_of(folder, task, phase)
    r = frozen(make(case), source, task, phase, case)
    _save(folder / task / f"{phase}_{case}.json.gz", r)
    print(task, phase, case, len(r["path"]), flush=True)


def run(folder, workers, tasks=TASKS, train_cases=TRAIN, test_cases=TEST, initial=transfer):
    folder.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        root = folder / task
        root.mkdir()
        state = initial(task)
        _save(root / "start.json.gz", state)
        print(task, _summary(state)["visits"], flush=True)
    with get_context("spawn").Pool(workers, maxtasksperchild=16) as pool:
        for phase in ("before", "after"):
            jobs = (
                [(folder, t, tasks[t][0], "train", train_cases) for t in tasks]
                if phase == "before"
                else []
            )
            jobs.extend((folder, t, tasks[t][0], phase, c) for c in test_cases for t in tasks)
            list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers)

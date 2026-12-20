"""R151 同源冻结对照，两条训练流分别从各自的 R150 末态恢复。"""

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save, job, migrate, read
from experiments.preview import ARCHIVE as PREVIOUS
from experiments.preview import TASKS as OLD
from experiments.preview import TEST as REPLAY
from scenarios.bounded import Energy, Gap, Stock, Thermal

ARCHIVE = PREVIOUS.parent / "portability151"
STREAMS = {"a": range(151001, 151007), "b": range(151021, 151027)}
TEST = range(151101, 151113)
MAKERS = dict(production=Stock, reserve=Energy, heat=Thermal, following=Gap)
TASKS = {
    "original": OLD,
    "scale": {t: (partial(m, look=12, verify_immediate=False),) for t, m in MAKERS.items()},
    "short": {t: (partial(m, verify_immediate=False),) for t, m in MAKERS.items()},
    "a": {t: (m,) for t, m in MAKERS.items()},
}
TASKS["b"] = TASKS["a"]
SIGNED = {t: (partial(m, signed=True),) for t, m in MAKERS.items()}


def donor(task, group):
    stream = "b" if group == "b" else "a"
    return PREVIOUS / stream / task / "learner.json.gz"


def transfer(task, group):
    src = donor(task, group)
    if group == "original":
        return read(src)
    return migrate(src, OLD[task][0](150001), TASKS[group][task][0](151001))


def schedule(group, phase):
    if phase == "train":
        return STREAMS.get(group, ())
    if phase == "after":
        return TEST if group in STREAMS else ()
    return {"original": TEST, "scale": REPLAY, "short": REPLAY, "a": (*TEST, *REPLAY), "b": ()}[
        group
    ]


def signed_start(folder, task):
    return migrate(
        folder / "a" / task / "learner.json.gz", MAKERS[task](151006), SIGNED[task][0](151006)
    )


def extra(folder, workers):
    # 同一 A 末态只更换阶段奖励，严格冻结权重和树。
    root = folder / "signed"
    for t in OLD:
        (root / t).mkdir(parents=True)
        _save(root / t / "start.json.gz", signed_start(folder, t))
    with get_context("spawn").Pool(workers) as pool:
        jobs = [(root, t, m, "before", c) for c in TEST for t, (m,) in SIGNED.items()]
        list(pool.imap_unordered(job, jobs))


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    for group, tasks in TASKS.items():
        for task in tasks:
            path = folder / group / task
            path.mkdir(parents=True)
            _save(path / "start.json.gz", transfer(task, group))
    with get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
        # 续训和冻结评测只共享只读起点。所有续训完成后才读取终点。
        jobs = [
            (folder / s, t, m, "train", cases)
            for s, cases in STREAMS.items()
            for t, (m,) in TASKS[s].items()
        ]
        for phase in ("before", "after"):
            for group, tasks in TASKS.items():
                jobs.extend(
                    (folder / group, t, m, phase, c)
                    for c in schedule(group, phase)
                    for t, (m,) in tasks.items()
                )
            list(pool.imap_unordered(job, jobs))
            jobs = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers)
    extra(args.folder, args.workers)

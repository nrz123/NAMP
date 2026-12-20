"""R152 同源冻结对照与双流续训。复现时需使用空目录。"""

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from experiments.bounded import ARCHIVE as PREVIOUS
from experiments.bounded import MAKERS
from experiments.bounded import TEST as REPLAY
from experiments.diverse import _save, job, migrate, read

ARCHIVE = PREVIOUS.parent / "portability152"
STREAMS = {"a": range(152001, 152009), "b": range(152021, 152029)}
TEST = range(152101, 152117)
OLD = {t: (make,) for t, make in MAKERS.items()}
TASKS = {t: (partial(make, calibrate=True),) for t, make in MAKERS.items()}


def donor(task, group):
    return PREVIOUS / ("b" if group == "b" else "a") / task / "learner.json.gz"


def transfer(task, group):
    src = donor(task, group)
    if group == "original":
        return read(src)
    return migrate(src, MAKERS[task](151001), TASKS[task][0](152001))


def schedule():
    yield "original", "before", TEST, OLD
    yield "a", "before", (*TEST, *REPLAY), TASKS
    yield "a", "after", TEST, TASKS
    yield "b", "after", TEST, TASKS


def run(folder, workers):
    for group in ("original", "a", "b"):
        for t in TASKS:
            path = folder / group / t
            path.mkdir(parents=True, exist_ok=False)
            _save(path / "start.json.gz", transfer(t, group))
    with get_context("spawn").Pool(workers, maxtasksperchild=40) as pool:
        jobs = [
            (folder / g, t, m, "train", cases)
            for g, cases in STREAMS.items()
            for t, (m,) in TASKS.items()
        ]
        for group, phase, cases, tasks in schedule():
            jobs.extend(
                (folder / group, t, m, phase, c) for c in cases for t, (m,) in tasks.items()
            )
            list(pool.imap_unordered(job, jobs))
            jobs = []


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.folder, args.workers)

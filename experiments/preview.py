"""R150 从 R149 末态分出两条训练流，使用相同初态冻结评测。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save, frozen, job, migrate
from experiments.horizons import ARCHIVE as PREVIOUS
from experiments.horizons import TASKS as OLD
from experiments.horizons import TEST as REPLAY
from scenarios.preview import EnergyPreview, GapPreview, StockPreview, ThermalPreview

ARCHIVE = PREVIOUS.parent / "portability150"
TASKS = dict(
    production=(StockPreview,),
    reserve=(EnergyPreview,),
    heat=(ThermalPreview,),
    following=(GapPreview,),
)
STREAMS = {"a": range(150001, 150011), "b": range(150021, 150031)}
TEST = range(150101, 150117)


def donor(task):
    return PREVIOUS / task / "learner.json.gz"


def transfer(task):
    return migrate(donor(task), OLD[task][0](149006), TASKS[task][0](150001))


def original(spec):
    folder, task, c = spec
    r = frozen(OLD[task][0](c), donor(task), task, "original", c)
    _save(folder / task / f"original_{c}.json.gz", r)


def run(folder, workers, include_original=True):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = []
    for stream, cases in STREAMS.items():
        for t, (make,) in TASKS.items():
            parent = folder / stream / t
            parent.mkdir(parents=True)
            _save(parent / "start.json.gz", transfer(t))
            jobs.append((parent.parent, t, make, "train", cases))
    with get_context("spawn").Pool(workers, maxtasksperchild=16) as pool:
        # 两条训练流都从同一个起点出发，迁入基线只需跑一次。
        jobs.extend(
            (folder / "a", t, make, "before", c) for c in TEST for t, (make,) in TASKS.items()
        )
        list(pool.imap_unordered(job, jobs))
        post = [
            (folder / s, t, make, "after", c)
            for c in (*TEST, *REPLAY)
            for s in STREAMS
            if s == "a" or c in TEST
            for t, (make,) in TASKS.items()
        ]
        list(pool.imap_unordered(job, post))
        if include_original:
            list(
                pool.imap_unordered(
                    original, [(folder / "a", t, c) for c in TEST for t in TASKS]
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers)

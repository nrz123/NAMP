"""R207. Continue both verified R206 streams with the unmodified flight trainer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight204, flight206
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _summary
from scenarios.flight203 import TASKS

ROOT = Path(__file__).resolve().parents[1] / "portability207"
TEST = range(207201, 207265)
TRAIN = {"a": range(207001, 207071, 2), "b": range(207002, 207072, 2)}


def training_tasks(group):
    return [
        (c, tuple(TASKS)[(i + (group == "b")) % len(TASKS)]) for i, c in enumerate(TRAIN[group])
    ]


def imported(group):
    source = flight206.ROOT / group
    state = read(source / "learned.json.gz")
    report = read(source / "training.json.gz")
    summary = _summary(state)
    assert len(report["episodes"]) == 35
    assert report["episodes"][-1]["info"]["after"] == summary
    return state, summary


@contextmanager
def protocol(module):
    with patch.multiple(
        module, imported=imported, training_tasks=training_tasks, TRAIN=TRAIN, TEST=TEST
    ):
        yield


def train(job):
    with protocol(flight204):
        flight204.train(job)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--groups", choices=TRAIN, nargs="+", default=list(TRAIN))
    a = ap.parse_args()
    preload()
    with ProcessPoolExecutor(max_workers=len(a.groups), mp_context=get_context("fork")) as pool:
        list(pool.map(train, [(a.folder, g, a.resume) for g in a.groups]))

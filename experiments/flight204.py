"""R204. One continuation in each independent R203 stream, common to all interventions."""

import argparse
import gc
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight203
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _summary
from scenarios.flight203 import TASKS

ROOT = Path(__file__).resolve().parents[1] / "portability204"
TEST = range(204201, 204265)
TRAIN = {"a": range(204001, 204071, 2), "b": range(204002, 204072, 2)}


def training_tasks(group):
    return [
        (c, tuple(TASKS)[(i + (group == "b")) % len(TASKS)]) for i, c in enumerate(TRAIN[group])
    ]


def imported(group):
    state = read(flight203.ROOT / group / "learned.json.gz")
    report = read(flight203.ROOT / group / "training.json.gz")
    summary = _summary(state)
    assert report["episodes"][-1]["info"]["after"] == summary
    return state, summary


@contextmanager
def protocol(module):
    with patch.multiple(module, imported=imported, training_tasks=training_tasks, TRAIN=TRAIN):
        yield


def train(job):
    # Collect cycles between episodes instead of repeatedly scanning a large
    # restored PUCT tree in the middle of a time-limited flight.
    original = flight203.setup

    def fresh(*a, **kw):
        gc.collect()
        return original(*a, **kw)

    prior = gc.get_threshold()
    try:
        gc.set_threshold(30000, 200, 200)
        with protocol(flight203), patch.object(flight203, "setup", fresh):
            flight203.train(job)
    finally:
        gc.set_threshold(*prior)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--groups", choices=TRAIN, nargs="+", default=list(TRAIN))
    a = ap.parse_args()
    preload()
    with get_context("fork").Pool(len(a.groups)) as pool:
        list(pool.imap_unordered(train, [(a.folder, g, a.resume) for g in a.groups]))

"""R207: closed-loop comparisons using the R206 and continued R207 snapshots."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197 import setup
from experiments.flight200_run import plan
from experiments.flight203 import Limited
from experiments.flight207 import ROOT, TEST, TRAIN, imported, training_tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

MODES = ("full", "off", "zero", "fine")
PRE = tuple("pre_" + k for k in MODES)
ARMS = PRE + MODES


@lru_cache(maxsize=4)
def frozen(root, g, pre):
    if pre:
        state, summary = imported(g)
    else:
        folder = root / g
        records = read(folder / "training.json.gz")["episodes"]
        assert [(r["seed"], r["task"]) for r in records] == training_tasks(g)
        summary = records[-1]["info"]["after"]
        state = read(folder / "learned.json.gz")
    digest = summary["state_sha256"]
    assert _digest(state) == digest
    p = setup(Limited(TEST.start, "near"))
    _restore(p, state, _identity(p))
    return p, digest


def planner(root, c, t, arm):
    assert arm in ARMS
    base, digest = frozen(root, stream(c), arm in PRE)
    p = setup(Limited(c, t), fine=arm.endswith("fine"))
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def flight(root, c, t, arm):
    p, digest = planner(root, c, t, arm)
    e = p.boundary.env
    log = []
    mode = arm.removeprefix("pre_")
    while not e.event(e.s) and e.steps < e.limit:
        d, r = plan(p, "full" if mode == "fine" else mode)
        p.execute(d)
        log.append(dict(**r, state=e.s.copy()))
    frame = p.boundary.frame
    return dict(
        seed=c,
        task=t,
        arm=arm,
        checkpoint=digest,
        log=log,
        event=e.event(e.s),
        frame=[frame.h, frame.origin],
    )


def prepare(root, arms):
    preload()
    for pre in sorted({a in PRE for a in arms}):
        for g in TRAIN:
            frozen(root, g, pre)
    gc.collect()
    gc.freeze()


def clean():
    gc.set_threshold(30000, 200, 200)
    gc.collect()


def job(spec):
    folder, root, c, t, arm = spec
    path = folder / f"{c}_{t}_{arm}.json.gz"
    if path.exists():
        return
    clean()
    f = flight(root, c, t, arm)
    _save(path, f)
    print(c, t, arm, f["event"], len(f["log"]), flush=True)


def run(folder, root, arms, workers):
    folder.mkdir(exist_ok=True, parents=True)
    prepare(root, arms)
    jobs = [
        (folder, root, c, t, a)
        for c in TEST
        for i, t in enumerate(TASKS)
        for a in np.roll(arms, (c + i) % len(arms)).tolist()
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    run(a.folder, a.root, a.arms, a.workers)

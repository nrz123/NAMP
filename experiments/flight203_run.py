"""Frozen, paired reachability trials. Initial chain replay is timed separately."""

import argparse
import gc
from copy import copy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197 import setup
from experiments.flight199_run import capture
from experiments.flight200_pairs import shadow
from experiments.flight201_run import observed
from experiments.flight202 import stopping
from experiments.flight203 import ROOT, Limited, imported
from experiments.flight203_feasible import TEST, training_tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

ARMS = ("pre", "fine", "post", "k1", "consecutive")


@lru_cache(maxsize=4)
def frozen(root, g, pre):
    if pre:
        state = imported(g)[0]
    else:
        log = read(root / g / "training.json.gz")
        if [(r["seed"], r["task"]) for r in log["episodes"]] != training_tasks(g):
            raise ValueError(f"unfinished training for {g}")
        state = read(root / g / "learned.json.gz")
        assert _digest(state) == log["episodes"][-1]["info"]["after"]["state_sha256"]
    p = setup(Limited(203001, "near"))
    _restore(p, state, _identity(p))
    return p, _digest(state)


def planner(root, c, task, arm):
    base, digest = frozen(root, stream(c), arm == "pre")
    p = setup(Limited(c, task), fine=arm == "fine")
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def mode(arm):
    return arm if arm in ("k1", "fine", "consecutive") else "fixed"


def flight(root, c, task, arm):
    p, digest = planner(root, c, task, arm)
    e = p.boundary.env
    audit = shadow(p)
    log = []
    with stopping(mode(arm)):
        while not e.event(e.s) and e.steps < e.limit:
            d, r = observed(p)
            p.execute(d)
            log.append(dict(**r, state=e.s.copy()))
        d, r, parts = capture(audit, "post", all_passes=True)
        for key in ("q", "action", "v", "calls", "contacts", "paths"):
            np.testing.assert_equal(r[key], log[0][key])
    frame = p.boundary.frame
    return dict(
        seed=c,
        task=task,
        arm=arm,
        checkpoint=digest,
        frame=[frame.h, frame.origin],
        log=log,
        event=e.event(e.s),
        initial=parts,
        cost=[r["calls"], r["cpu"]],
    )


def job(spec):
    folder, root, c, task, arm = spec
    path = folder / f"{c}_{task}_{arm}.json.gz"
    if path.exists():
        return
    data = flight(root, c, task, arm)
    _save(path, data)
    print(c, task, arm, data["event"], len(data["log"]), flush=True)


def run(folder, root, arms, workers, groups=("a", "b")):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for arm in arms:
        for g in groups:
            frozen(root, g, arm == "pre")
    jobs = [
        (folder, root, c, task, m)
        for g in groups
        for c in TEST
        if stream(c) == g
        for k, task in enumerate(TASKS)
        for m in np.roll(arms, (c + k) % len(arms)).tolist()
    ]
    gc.collect()
    gc.freeze()
    with get_context("fork").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--groups", choices=("a", "b"), nargs="+", default=("a", "b"))
    args = parser.parse_args()
    run(args.folder, args.root, args.arms, args.workers, args.groups)

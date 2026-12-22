"""R208. Paired fixed-rule replication and out-of-sample confirmation on Flight203."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import setup
from experiments.flight201 import stopping
from experiments.flight201_run import observed
from experiments.flight203 import Limited
from experiments.flight207_shadow import PrivateNodes
from experiments.flight208 import ROOT, TEST
from experiments.flight208_probe import Probe
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import search
from namp.graph import GOAL
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

# Disjoint from the selection seeds, the training set and prior rounds.
CONFIRM = range(2087401, 2087529)
PRIMARY = ("full", "k2", "fine")
SECONDARY = ("resume", "latch", "k1", "k3", "streak", "prob")
SPLITS = {"screen": TEST, "confirm": CONFIRM}


class FineGate:
    """Fine evidence is read separately in every value iteration, before choosing a scale."""

    def __init__(self, mode):
        self.mode = mode
        self.ever = False
        self.count = 0

    def check(self, mass):
        hit = mass > 0
        self.ever |= hit
        self.count = self.count + 1 if hit else 0
        if self.mode == "resume":
            return hit
        if self.mode == "latch":
            return self.ever
        if self.mode == "prob":
            return mass >= 0.5
        assert self.mode == "streak"
        return self.count >= 2


@contextmanager
def rule(mode):
    if mode in ("k1", "k2", "k3", "full", "fine"):
        with stopping("fixed" if mode == "full" else mode):
            yield
        return
    # One gate per flight. Streak is reset at every physical action.
    gate = FineGate(mode)
    original = search.choose_direction
    step = None

    def decide(p, graph, chain):
        nonlocal step
        if graph.source_exp is None:
            if step != p.boundary.env.steps:
                gate.count = 0
                step = p.boundary.env.steps
            if gate.check(chain["events"].get(GOAL, 0)):
                p.metrics["anchor_stops"] += 1
                p.metrics["fine_stops"] += 1
                return None
        return original(p, graph, chain)

    with patch.object(search, "choose_direction", decide):
        yield


@lru_cache(maxsize=2)
def frozen(root, group):
    state = read(root / group / "learned.json.gz")
    p = setup(Limited(TEST.start, "near"))
    _restore(p, state, _identity(p))
    return p, _digest(state)


def planner(root, c, t, mode, *, legacy_regions=True):
    base, digest = frozen(root, stream(c))
    env = Limited(c, t)
    env.state_domain = None  # Preserve both R208 and the pre-R209 overlap check.
    p = setup(env, fine=mode == "fine", legacy_regions=legacy_regions, replay_r209=True)
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def flight(root, c, t, mode):
    p, digest = planner(root, c, t, mode)
    e = p.boundary.env
    log = []
    probe = Probe() if mode == "full" else None
    with rule(mode):
        while not e.event(e.s) and e.steps < e.limit:
            d, r = probe.step(p) if probe else observed(p)
            p.execute(d)
            log.append(dict(**r, state=e.s.copy()))
    return dict(seed=c, task=t, mode=mode, digest=digest, log=log, event=e.event(e.s))


def job(args):
    dest, root, c, t, mode = args
    path = dest / f"{c}_{t}_{mode}.json.gz"
    if path.exists():
        assert read(path)["digest"] == frozen(root, stream(c))[1]
        return
    gc.collect()
    result = flight(root, c, t, mode)
    _save(path, result)
    print(c, t, mode, result["event"], len(result["log"]), flush=True)


def prepare(root):
    preload()
    for group in "ab":
        frozen(root, group)
        gc.collect()
    gc.freeze()
    gc.set_threshold(30000, 100, 100)


def run(folder, root, splits, modes, workers):
    folder.mkdir(parents=True, exist_ok=True)
    prepare(root)
    jobs = [
        (folder, root, c, t, m)
        for split in splits
        for c in SPLITS[split]
        for i, t in enumerate(TASKS)
        for m in np.roll(modes, (c + i) % len(modes)).tolist()
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--splits", choices=SPLITS, nargs="+", default=list(SPLITS))
    ap.add_argument("--modes", choices=PRIMARY + SECONDARY, nargs="+", default=PRIMARY)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run(args.folder, args.root, args.splits, args.modes, args.workers)

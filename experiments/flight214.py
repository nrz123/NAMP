"""R214. Matched continuations of the decision-centered R213 checkpoints."""

import argparse
import gc
from dataclasses import asdict
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

from experiments.flight197 import Training, setup
from experiments.flight198 import sampling
from experiments.flight203 import Limited
from experiments.flight209 import GROUPS
from experiments.flight213 import ROOT as PREVIOUS
from experiments.flight213 import Frozen, Train
from experiments.flight213 import config as previous_config
from experiments.flight213 import load as previous_load
from experiments.hover180 import CAP, read
from experiments.hover181 import LIMIT
from experiments.hover181_warm import preload
from namp import RegionPlanner, trajectory
from namp.candidate import schedule
from namp.training import _digest, _exclusive, _identity, _restore, _save, _snapshot, _summary
from scenarios.flight203 import TASKS

ROOT = PREVIOUS.parent / "portability214"
SOURCE = PREVIOUS / "centered"
ARMS = ("control", "r214")
TEST = range(214201, 214233)
BANKS = {}


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return previous_config("centered")


def tasks(group):
    offset = GROUPS.index(group)
    return [
        (214001 + 2 * i + offset, tuple(TASKS)[(i + offset) % len(TASKS)]) for i in range(14)
    ]


def make(seed, task, arm, cls=Train):
    p = setup(Limited(seed, task), cls, legacy_regions=False, config=config(arm))
    p.root_scheduler = schedule
    p.prioritize_inherited = True
    p.limit_by_span = True
    p.center_on_state = True
    p.filter_self_loops = p.rerank_blend = arm == "r214"
    p.signed_mode = "scalar"
    p.audit_channels = cls is Frozen
    return p


def load(folder, arm):
    state = read(folder / "learned.json.gz")
    report = read(folder / "training.json.gz")
    info = report["end"] if "end" in report else report["episodes"][-1]["after"]
    assert _digest(state) == info["state_sha256"]
    p = make(TEST.start, "near", arm, RegionPlanner)
    _restore(p, state, _identity(p))
    return p, info


def worker(root, arm, group):
    # Each worker owns exactly one continuation. The parent stays read-only and
    # fork isolates all tensors, including visits of previously learned nodes.
    gc.disable()
    folder = root / arm / group
    folder.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder / "train.lock"):
        run_stream(folder, arm, group)


def run_stream(folder, arm, group):
    base, start = BANKS[group]
    original = base
    dest = folder / "learned.json.gz"
    log = folder / "training.json.gz"
    progress = folder / "halfway.json.gz"
    meta = dict(
        arm=arm,
        group=group,
        original=start,
        config=asdict(config(arm)),
        limit=LIMIT,
        cap=CAP,
        limit_by_span=True,
        center_on_state=True,
        filter_self_loops=arm == "r214",
        rerank_blend=arm == "r214",
    )
    if log.exists():
        r = read(log)
        assert all(r[k] == v for k, v in meta.items())
        assert len(r["episodes"]) == len(tasks(group))
        assert _digest(read(dest)) == r["end"]["state_sha256"]
        return
    history = []
    updates = start["c_updates"]
    if progress.exists():
        r = read(progress)
        assert all(r[k] == v for k, v in meta.items())
        history = r["episodes"]
        assert [(d["seed"], d["task"]) for d in history] == tasks(group)[: len(history)]
        base = make(TEST.start, "near", arm, RegionPlanner)
        assert _digest(r["state"]) == r["digest"]
        updates = _restore(base, r["state"], _identity(base))
        del r
        # The resumed tree has the same lifetime as a forked source. Do not
        # traverse all archived nodes in an unrelated timed planning step.
        gc.collect()
        gc.freeze()
    for seed, task in tasks(group)[len(history) :]:
        gc.collect()
        p = make(seed, task, arm)
        assert _identity(p) == _identity(original)
        # Match a checkpoint reload: new optimizer, transferred weights, fresh
        # environment and regional field. Only durable statistics survive.
        p.C.restore_weights(base.C.checkpoint_weights())
        p.branch = base.branch
        p.tree = base.tree
        p.legacy = base.legacy
        for node in p.tree.values():
            node.restored = True
        p.successful_directions = [a.copy() for a in base.successful_directions]
        p.explore = True
        Training.costs.clear()
        with sampling("apart"):
            window = trajectory.collect(p)
        e = p.boundary.env
        updates += len(window["updates"])
        history.append(
            dict(
                seed=seed,
                task=task,
                event=e.event(e.s),
                window=window,
                metrics=dict(p.metrics),
                costs=Training.costs.copy(),
                updates=updates,
                contexts=len(p.tree),
            )
        )
        assert p.branch == start["branches"] + len(history)
        print(
            arm,
            group,
            seed,
            task,
            e.steps,
            e.event(e.s),
            len(window["pairs"]),
            len(window["updates"]),
            len(Training.costs),
            max(t[1] for t in Training.costs),
            flush=True,
        )
        base = p
        if len(history) % 2 == 0 and len(history) < len(tasks(group)):
            state = _snapshot(p, _identity(p), updates - len(window["updates"]))
            _save(progress, dict(**meta, episodes=history, state=state, digest=_digest(state)))
            del state
    state = _snapshot(p, _identity(p), updates - len(window["updates"]))
    end = _summary(state)
    assert end["c_updates"] == updates and end["visits"] == start["visits"] + 2 * sum(
        len(r["window"]["pairs"]) for r in history
    )
    _save(dest, state)
    _save(log, dict(**meta, episodes=history, end=end))
    progress.unlink(missing_ok=True)
    print("saved", arm, group, end["c_updates"], end["visits"], flush=True)


def train(root, arms, groups, workers):
    gc.disable()
    preload()
    for g in groups:
        if g not in BANKS:
            BANKS[g] = previous_load(SOURCE / g, "centered")
        print("loaded", g, flush=True)
        gc.collect()
    ctx = get_context("fork")
    jobs = [(root, a, g) for g in dict.fromkeys(groups) for a in ARMS if a in arms]
    live = {}
    failures = []
    gc.freeze()
    try:
        while jobs or live:
            while jobs and len(live) < workers:
                args = jobs.pop(0)
                proc = ctx.Process(target=worker, args=args)
                proc.start()
                live[proc.sentinel] = (proc, args)
            for fd in wait(list(live)):
                proc, args = live.pop(fd)
                proc.join()
                if proc.exitcode:
                    failures.append((args, proc.exitcode))
                    print("interrupted", failures[-1], flush=True)
                proc.close()
    finally:
        gc.unfreeze()
        BANKS.clear()
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("workers must be positive")
    train(a.folder, a.arms, a.groups, a.workers)

"""R209. Independent paired continuations of the two frozen R208 streams."""

import argparse
import gc
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

from experiments.flight197 import CONFIG, Training, setup
from experiments.flight198 import sampling
from experiments.flight203 import Limited
from experiments.flight208 import ROOT as SOURCE
from experiments.hover180 import CAP, read
from experiments.hover181 import LIMIT
from experiments.hover181_warm import preload
from namp import trajectory
from namp.training import _save, _summary, training_session
from scenarios.flight203 import TASKS

ROOT = SOURCE.parent / "portability209"
ARMS = ("overlap", "bounded")
GROUPS = ("a", "b")
TEST = range(209201, 209233)


def tasks(group):
    j = GROUPS.index(group)
    return [(209001 + 2 * i + j, tuple(TASKS)[(i + j) % len(TASKS)]) for i in range(14)]


def make(seed, task, arm, cls=Training):
    if arm not in ARMS:
        raise ValueError(arm)
    e = Limited(seed, task)
    if arm == "overlap":
        e.state_domain = None
    elif not e.state_domain:
        raise ValueError("bounded flight requires a declared domain")
    return setup(e, cls, legacy_regions=False, replay_r209=True)


def train(job, *, source_root=SOURCE, schedule=tasks, build=make):
    root, arm, group = job
    gc.set_threshold(30000, 200, 200)
    folder = root / arm / group
    folder.mkdir(exist_ok=True, parents=True)
    source = source_root / group / "learned.json.gz"
    dest = folder / "learned.json.gz"
    log = folder / "training.json.gz"
    original = _summary(read(source))
    saved = read(log) if log.exists() else None
    if saved is not None:
        assert saved["original"] == original and saved["config"] == asdict(CONFIG)
        assert saved["arm"] == arm and saved["group"] == group
        assert saved["limit"] == LIMIT and saved["cap"] == CAP
    history = saved["episodes"] if saved else []
    assert [(z["seed"], z["task"]) for z in history] == schedule(group)[: len(history)]
    last = history[-1]["after"] if history else original
    assert (dest.exists() == bool(history)) and (not history or _summary(read(dest)) == last)
    for seed, task in schedule(group)[len(history) :]:
        gc.collect()
        p = build(seed, task, arm)
        e = p.boundary.env
        Training.costs.clear()
        with training_session(p, dest, source=source) as (info, commit):
            assert info["loaded"] and info["before"] == last
            p.explore = True
            with sampling("apart"):
                result = trajectory.collect(p)
            commit()
        last = info["after"]
        history.append(
            dict(
                seed=seed,
                task=task,
                event=e.event(e.s),
                after=last,
                window=result,
                metrics=dict(p.metrics),
                costs=Training.costs.copy(),
            )
        )
        _save(
            log,
            dict(
                config=asdict(CONFIG),
                cap=CAP,
                limit=LIMIT,
                arm=arm,
                group=group,
                original=original,
                episodes=history,
            ),
        )
        print(
            arm,
            group,
            seed,
            task,
            e.steps,
            e.event(e.s),
            len(result["pairs"]),
            len(result["updates"]),
            len(Training.costs),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a = ap.parse_args()
    preload()
    jobs = [(a.folder, arm, g) for arm in dict.fromkeys(a.arms) for g in GROUPS]
    with get_context("fork").Pool(len(jobs)) as pool:
        pool.map(train, jobs)

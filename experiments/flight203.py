"""R203. Continue both R202 fixed streams on seven paired start conditions."""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

from experiments.flight197 import CONFIG, Training, setup
from experiments.flight197 import Limited as Original
from experiments.flight198 import sampling
from experiments.flight202 import ROOT as PARENT
from experiments.flight203_feasible import TRAIN, training_tasks
from experiments.hover180 import read
from experiments.hover180_run import Meter
from experiments.hover181_warm import preload
from namp import trajectory
from namp.training import _identity, _save, _summary, training_session
from scenarios.flight203 import Flight

ROOT = Path(__file__).resolve().parents[1] / "portability203"


class Limited(Meter, Flight):
    begin = Original.begin


def imported(g):
    state = read(PARENT / "fixed" / g / "learned.json.gz")
    identity = _identity(setup(Limited(TRAIN[g].start, "near")))
    assert state["identity"] == _identity(setup(Original(TRAIN[g].start, 1.2)))
    assert set(identity) - set(state["identity"]) == {"starts"}
    assert all(
        identity[k] == v for k, v in state["identity"].items() if k not in ("task", "distances")
    )
    return dict(state, identity=identity), _summary(state)


def train(job):
    root, group, resume = job
    folder = root / group
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "learned.json.gz"
    if dest.exists() and not resume:
        raise FileExistsError(dest)
    state, original = imported(group)
    source = folder / "imported.json.gz"
    _save(source, state)
    assert read(source) == state
    episodes = []
    if dest.exists():
        log = read(folder / "training.json.gz")
        episodes = log["episodes"]
        assert log["original"] == original and log["config"] == asdict(CONFIG)
        assert [(z["seed"], z["task"]) for z in episodes] == training_tasks(group)[
            : len(episodes)
        ]
        assert episodes[-1]["info"]["after"] == _summary(read(dest))
    for c, task in training_tasks(group)[len(episodes) :]:
        e = Limited(c, task)
        p = setup(e, Training)
        Training.costs.clear()
        with training_session(p, dest, source=source) as (info, commit):
            p.explore = True
            with sampling("apart"):
                result = trajectory.collect(p)
            commit()
        episodes.append(
            dict(
                seed=c,
                task=task,
                window=result,
                info=info,
                metrics=dict(p.metrics),
                costs=Training.costs.copy(),
            )
        )
        _save(
            folder / "training.json.gz",
            dict(config=asdict(CONFIG), original=original, episodes=episodes),
        )
        print(
            group,
            c,
            task,
            e.steps,
            e.event(e.s),
            len(result["pairs"]),
            len(result["updates"]),
            len(Training.costs),
            flush=True,
        )
    source.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--groups", choices=TRAIN, nargs="+", default=list(TRAIN))
    args = parser.parse_args()
    preload()
    jobs = [(args.folder, g, args.resume) for g in args.groups]
    if len(jobs) == 1:
        train(jobs[0])
    else:
        with get_context("fork").Pool(len(jobs)) as pool:
            list(pool.imap_unordered(train, jobs))

"""Paired R210 continuations, both read the same R209 bounded source per stream."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.flight197 import Training, setup
from experiments.flight203 import Limited
from experiments.flight209 import GROUPS
from experiments.flight209 import ROOT as PREVIOUS
from experiments.flight209 import train as continue_stream
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS

ROOT = PREVIOUS.parent / "portability210"
SOURCE = PREVIOUS / "bounded"
ARMS = ("r209", "r210")
TEST = range(210201, 210233)


def tasks(group):
    offset = GROUPS.index(group)
    return [
        (210001 + 2 * i + offset, tuple(TASKS)[(i + offset) % len(TASKS)]) for i in range(14)
    ]


def make(seed, task, arm, cls=Training):
    if arm not in ARMS:
        raise ValueError(arm)
    e = Limited(seed, task)
    assert e.state_domain
    return setup(e, cls, legacy_regions=False, replay_r209=arm == "r209")


def train(job):
    continue_stream(job, source_root=SOURCE, schedule=tasks, build=make)


def trace(planner, decision, arm):
    """Read the selected proxy after the timer stops. Never query additional dynamics."""
    assert planner.replay_escape == (arm == "r209")
    passes = decision.passes
    p = passes[planner.c.value_iterations - 1]
    key = "pending" if arm == "r210" else "missing"
    needed = sum(x > 0 for x in p[key])
    absent = sum(x > 0 for x in p["missing"])
    assert needed >= absent
    extra = len(passes) - planner.c.value_iterations
    assert extra == int(needed > 0) and planner.c.root_extra_iterations == 1
    boundary = planner.boundary
    target = planner.root_predictions[decision.action]
    view = planner.regions.view(planner.fine_exp)
    try:
        if boundary.event(target):
            source = "terminal"
        else:
            source = view.provenance(boundary.point(target))
    finally:
        planner.regions.release_queries()
    return dict(
        extra=extra,
        pending=needed,
        absent=absent,
        inherited_only=int(needed > 0 and not absent),
        left=sum(x > 0 for x in passes[-1][key]),
        selected_source=source,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    preload()
    jobs = [
        (a.folder, arm, g) for arm in dict.fromkeys(a.arms) for g in dict.fromkeys(a.groups)
    ]
    if a.workers == 1:
        for job in jobs:
            train(job)
    else:
        with ProcessPoolExecutor(
            max_workers=min(len(jobs), a.workers), mp_context=get_context("fork")
        ) as pool:
            list(pool.map(train, jobs))

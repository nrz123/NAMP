"""Matched closed loops and single-decision interventions for R200."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import copy
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import DISTANCES, Limited, setup
from experiments.flight197_run import flags, measure
from experiments.flight199_run import frozen
from experiments.flight200 import ROOT, TEST, source
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _identity, _save

ARMS = ("pre", "pre_off", "post", "post_off")
EPS = 1e-6


def bank(root, c, arm):
    g = stream(c)
    return source(g) if arm.startswith("pre") else root / "center" / g / "learned.json.gz"


def planner(root, c, k, arm):
    base, digest = frozen(bank(root, c, arm))
    p = setup(Limited(c, DISTANCES[k]))
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


@contextmanager
def no_writes(p, *, fine=False):
    """Block new coarse (or fine) estimates across passes of this decision."""
    field = p.regions
    store = field._store
    blocked = []

    def intercept(c, w, item):
        if (max(w) == 1) == fine:
            blocked.append(item.value)
        else:
            store(c, w, item)

    with patch.object(field, "_store", intercept):
        yield blocked


def plan(p, kind="full"):
    codes = []

    def observe(levels, g, phase):
        if phase == "begin" and g is levels[-1]:
            codes.append([h.regions.anchor(h.points[h.root]) or 0 for h in levels])

    p.observe_backup = observe
    try:
        if kind not in ("full", "off", "zero", "fine_off"):
            raise ValueError(kind)
        guard = (
            no_writes(p, fine=kind == "fine_off")
            if kind in ("off", "fine_off")
            else nullcontext([])
        )
        with guard as blocked:
            d, r = measure(p, "post", mask=kind == "zero")
    finally:
        del p.observe_backup
    assert len(codes) == len(d.passes)
    r.update(codes=codes, blocked=len(blocked))
    return d, r


def flight(root, c, k, arm):
    p, digest = planner(root, c, k, arm)
    e = p.boundary.env
    log = []
    while not e.event(e.s) and e.steps < e.limit:
        d, r = plan(p, "off" if arm.endswith("_off") else "full")
        if not e.steps:
            first = d.credits[0]
            prior = p.C.prior(first.matrix, heads=first.heads).detach().numpy()
        p.execute(d)
        log.append(dict(**r, **flags(r), state=e.s.copy()))
    f = p.boundary.frame
    return dict(
        seed=c,
        k=k,
        arm=arm,
        checkpoint=digest,
        log=log,
        first=prior,
        event=e.event(e.s),
        frame=[f.h, f.origin],
    )


def job(spec):
    folder, root, c, k, arm = spec
    path = folder / f"{c}_{k}_{arm}.json.gz"
    if path.exists():
        return
    episode = flight(root, c, k, arm)
    _save(path, episode)
    print(c, k, arm, episode["event"], len(episode["log"]), flush=True)


def pool_run(jobs, worker, root, arms, workers):
    preload()
    for arm in arms:
        for c in TEST[:2]:
            frozen(bank(root, c, arm))
    with get_context("fork").Pool(workers) as pool:
        list(pool.imap_unordered(worker, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--phase", choices=["pre", "post", "all"], default="all")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    tasks = tuple(a for a in ARMS if args.phase == "all" or a.startswith(args.phase))
    jobs = [
        (args.folder, args.root, c, k, m)
        for c in TEST
        for k in range(3)
        for m in np.roll(tasks, (c + k) % len(tasks)).tolist()
    ]
    pool_run(jobs, job, args.root, tasks, args.workers)

"""Held-out causal test of first-axis preferences, limited to 3.6 m starts."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import DISTANCES, ROOT, TEST, Limited, setup
from experiments.flight197_run import checkpoint, measure
from experiments.hover181_warm import preload
from namp import search
from namp.training import _identity, _restore, _save

AXES = "x y z rx ry rz vx vy vz wx wy wz".split()


def force_axis(c, index, root=ROOT):
    e = Limited(c, DISTANCES[-1])
    p = setup(e)
    _restore(p, checkpoint(root, c, "post"), _identity(p))
    p.branch += 1
    original = search.choose_direction
    used = False

    def choose(planner, g, z):
        nonlocal used
        credit = original(planner, g, z)
        if used:
            return credit
        options = search.candidates(planner, g.exp)
        step = np.eye(12, dtype=int)[index]
        assert not any(g.exp) and np.array_equal(options[2 + index], step)
        used = True
        return replace(credit, direction=step, reference=None)

    log = []
    with patch.object(search, "choose_direction", choose):
        while not e.event(e.s) and e.steps < e.limit:
            d, r = measure(p, "post")
            if not e.steps:
                assert r["paths"][0][0] == np.eye(12, dtype=int)[index].tolist()
            p.execute(d)
            log.append([r["action"], r["calls"], r["cpu"]])
    return dict(seed=c, axis=index, log=log, event=e.event(e.s), end=e.s)


def job(spec):
    folder, root, c, j = spec
    path = folder / f"{c}_{j}.json.gz"
    if not path.exists():
        r = force_axis(c, j, root)
        _save(path, r)
        print(c, j, len(r["log"]), r["event"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    jobs = [(args.folder, args.root, c, j) for c in TEST for j in range(len(AXES))]
    np.random.default_rng(197).shuffle(jobs)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=16) as pool:
        list(pool.imap_unordered(job, jobs))

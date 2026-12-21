"""Frozen full flights on new seeds; interventions only at the first coarsening."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197_axes import AXES
from experiments.flight197_run import flags, measure
from experiments.flight198 import ARMS, DISTANCES, ROOT, TEST, Limited, read, setup, source
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import search
from namp.training import _identity, _restore, _save

DIRECTIONS = tuple("axis" + str(i) for i in range(len(AXES)))


def bank(root, arm, c):
    g = stream(c)
    return (
        source(g)
        if arm == "parent" or arm in DIRECTIONS
        else root / arm / g / "learned.json.gz"
    )


def planner(root, c, k, arm):
    e = Limited(c, DISTANCES[k])
    p = setup(e)
    _restore(p, read(bank(root, arm, c)), _identity(p))
    p.branch += 1
    assert not p.explore
    return p


@contextmanager
def forced(arm):
    idx = DIRECTIONS.index(arm)
    original = search.choose_direction
    used = False

    def choose(p, g, z):
        nonlocal used
        credit = original(p, g, z)
        if used:
            return credit
        options = search.candidates(p, g.exp)
        step = np.eye(12, dtype=int)[idx]
        assert not any(g.exp) and np.array_equal(options[2 + idx], step)
        used = True
        return replace(credit, direction=step, reference=None)

    with patch.object(search, "choose_direction", choose):
        yield
    assert used


def run(root, c, k, arm):
    p = planner(root, c, k, arm)
    e = p.boundary.env
    log = []
    with forced(arm) if arm in DIRECTIONS else nullcontext():
        while not e.event(e.s) and e.steps < e.limit:
            d, r = measure(p, "post")
            f = flags(r)
            if not e.steps:
                credit = d.credits[0]
                prob = p.C.prior(credit.matrix, heads=credit.heads).detach().numpy()
                first = dict(
                    path=r["paths"][0],
                    q=r["q"],
                    v=r["v"],
                    contacts=r["contacts"],
                    exact=r["exact"],
                    centers=r["centers"],
                    prior=prob,
                )
                if arm in DIRECTIONS:
                    assert (
                        r["paths"][0][0]
                        == np.eye(12, dtype=int)[DIRECTIONS.index(arm)].tolist()
                    )
            p.execute(d)
            log.append(
                dict(
                    action=d.action,
                    calls=r["calls"],
                    cpu=r["cpu"],
                    fine=f["fine"],
                    coarse=f["coarse"],
                    strict=f["strict"],
                    root=f["projected"],
                    iters=len(d.passes),
                    exp=r["paths"][-1][-1],
                )
            )
    m = p.metrics
    return dict(
        seed=c,
        k=k,
        arm=arm,
        first=first,
        log=log,
        event=e.event(e.s),
        end=e.s,
        frame=[p.boundary.frame.h, p.boundary.frame.origin],
        steps=e.steps,
        oracle=m["oracle_samples"],
        iterations=m["complete_iterations"],
        nodes=m["restored_puct_context_hits"],
    )


def job(spec):
    folder, root, c, k, arm = spec
    path = folder / f"{c}_{k}_{arm}.json.gz"
    if not path.exists():
        z = run(root, c, k, arm)
        _save(path, z)
        print(c, k, arm, z["steps"], z["event"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=("base", "learned", "all"), default="all")
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    arms = dict(base=("parent", *DIRECTIONS), learned=ARMS[1:], all=(*ARMS, *DIRECTIONS))[
        args.mode
    ]
    jobs = [(args.folder, args.root, c, k, a) for c in TEST for k in range(3) for a in arms]
    np.random.default_rng(198).shuffle(jobs)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool:
        list(pool.imap_unordered(job, jobs))

"""Exploratory wind retest at one selected, successful still-start flight."""

import argparse
import gc
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import flags, measure
from experiments.flight200_pairs import alternative, intervention, shadow
from experiments.flight203 import ROOT
from experiments.flight203_run import planner
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _save

CASE = 203203
STEP = 3
WINDS = range(20300001, 20300033)


def retest(seed):
    p = shadow(reference)
    if seed:
        p.boundary.env.resample_future(seed)
    return dict(seed=seed, full=alternative(p, command), zero=alternative(p, other, successor))


def run(raw, root, workers):
    global reference, command, other, successor
    preload()
    episode = read(raw / f"{CASE}_still_post.json.gz")
    reference, digest = planner(root, CASE, "still", "post")
    assert digest == episode["checkpoint"]
    costs = []
    for i in range(STEP + 1):
        if i == STEP:
            x, successor = intervention(reference, "zero")
            other = x["action"]
            costs.append([x["calls"], x["cpu"]])
        d, r = measure(reference, "post")
        rec = episode["log"][i]
        assert np.array_equal(d.action, rec["action"]) and np.array_equal(r["q"], rec["q"])
        costs.append([r["calls"], r["cpu"]])
        if i < STEP:
            reference.execute(d)
    assert flags(r)["strict"]
    command = d.action
    gc.collect()
    gc.freeze()
    with get_context("fork").Pool(workers) as pool:
        trials = pool.map(retest, [0, *WINDS], chunksize=1)
    _save(root / "retest.json.gz", dict(costs=costs, full=command, zero=other, trials=trials))
    for k in ("full", "zero"):
        print(k, trials[0][k]["event"], sum(t[k]["event"] == 1 for t in trials[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.raw, args.root, args.workers)

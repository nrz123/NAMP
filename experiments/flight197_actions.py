"""Hold the backed-up field fixed. Replace just one physical command, then replan."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import ROOT, TEST, Limited, setup
from experiments.flight197_run import checkpoint, measure
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _identity, _restore, _save


def replace_one(spec):
    root, seed, k, t = spec
    data = read(root / f"{seed}.json.gz")["data"][k]["flights"]["post"]
    e = Limited(seed, data["distance"])
    p = setup(e)
    _restore(p, checkpoint(root, seed, "post"), _identity(p))
    p.branch += 1
    r = data["records"][t]
    alt = tuple(r["counter"]["null_action"])
    choose = p._choose_action

    def intervene(*args):
        d = choose(*args)
        if e.steps != t:
            return d
        assert np.array_equal(d.action, r["action"])
        # Before the planner issues its execution ticket, check the alternative
        # through the very same physical oracle and charge any extra prediction.
        p.increment.predict(p, p.plan_root, [alt])
        return replace(d, action=alt)

    log = []
    with patch.object(p, "_choose_action", intervene):
        while not e.event(e.s) and e.steps < e.limit:
            d, s = measure(p, "post")
            if e.steps <= t:
                ref = data["records"][e.steps]
                assert np.array_equal(s["v"], ref["v"]) and np.array_equal(s["q"], ref["q"])
                assert np.array_equal(d.action, ref["action"] if e.steps < t else alt)
            p.execute(d)
            log.append([d.action, s["calls"], s["cpu"]])
    return dict(seed=seed, k=k, step=t, log=log, event=e.event(e.s), end=e.s)


def jobs(root):
    for c in TEST:
        for k, g in enumerate(read(root / f"{c}.json.gz")["data"]):
            for r in g["probes"]:
                yield root, c, k, r["step"]


def run_actions(root, workers=6):
    preload()
    with get_context("fork").Pool(workers) as pool:
        out = pool.map(replace_one, jobs(root))
    _save(root / "actions.json.gz", out)
    print(len(out), "paired physical action interventions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    run_actions(args.root, args.workers)

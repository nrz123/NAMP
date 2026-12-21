"""Re-evaluate the ninth decision only when at least two rankings differ at the top."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.hover180 import Hover, read
from experiments.hover181_warm import preload
from experiments.hover194 import run
from experiments.hover195 import CASES
from namp import RegionPlanner
from namp.training import _save

SWITCH = ("base", "lateCut", "lateBridge")
STEP = 8


def picks(f):
    if len(f["base"]["records"]) <= STEP:
        return {}
    return {a: int(np.argmax(f[a]["records"][STEP]["q"][: len(Hover.actions)])) for a in SWITCH}


def generate(folder, cases):
    for c in cases:
        f = {a: read(folder / f"{c}_{a}.json.gz") for a in SWITCH}
        if len(set(picks(f).values())) > 1:
            for j in range(len(Hover.actions)):
                yield folder, c, j


def job(spec):
    folder, c, j = spec
    path = folder / f"switch_{c}_{j}.json.gz"
    if path.exists():
        return
    orig = RegionPlanner._choose_action
    action = tuple(Hover.actions[j])

    def choose(p, g, step, passes, credits):
        d = orig(p, g, step, passes, credits)
        if step != STEP:
            return d
        assert action in p.root_predictions
        return replace(d, action=action)

    with patch.object(RegionPlanner, "_choose_action", choose):
        z = run(c, "d12")
    rec = [
        {k: r[k] for k in ("action", "cpu", "calls", "reward", "stop") if k in r}
        for r in z["records"]
    ]
    _save(path, dict(case=c, j=j, source=z["source"], records=rec))
    print(c, j, rec[-1]["stop"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, generate(args.folder, args.cases)))

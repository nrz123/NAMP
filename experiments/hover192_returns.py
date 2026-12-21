"""Intervene once at execution. Future states, winds and full replanning are untouched."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.hover180 import Hover, read
from experiments.hover181_warm import preload
from experiments.hover192 import CASES, run
from namp import RegionPlanner
from namp.training import _save


def actions(folder, c):
    split = read(folder / f"{c}_split.json.gz")["records"][0]["action"]
    return list(dict.fromkeys(tuple(x) for x in [*Hover.actions, split]))


def force_first(c, action):
    original = RegionPlanner._choose_action

    def choose(p, graph, step, passes, credits):
        decision = original(p, graph, step, passes, credits)
        if step:
            return decision
        # A continuous split-field control may not be a full-arm representative.
        # Charge any additional nominal prediction before the clock stops.
        if action not in p.root_predictions:
            p.increment.row(p, p.plan_root, action)
        assert action in p.root_predictions
        return replace(decision, action=action)

    with patch.object(RegionPlanner, "_choose_action", choose):
        z = run(c, "full")
    return dict(
        case=c,
        source=z["source"],
        action=action,
        q=z["records"][0]["audit"]["q"],
        records=[
            {k: r[k] for k in ("action", "cpu", "wall", "calls", "reward", "stop") if k in r}
            for r in z["records"]
        ],
    )


def job(spec):
    path, c, action = spec
    if not path.exists():
        z = force_first(c, action)
        _save(path, z)
        print(path.name, len(z["records"]), z["records"][-1]["stop"], flush=True)


def jobs(folder, cases):
    for c in cases:
        for j, a in enumerate(actions(folder, c)):
            yield folder / f"return_{c}_{j}.json.gz", c, a


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder, args.cases)))

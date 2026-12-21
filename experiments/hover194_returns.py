"""Generate common first-action labels on the new cohort only."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.hover180 import Hover
from experiments.hover181_warm import preload
from experiments.hover194 import FRESH, run
from namp import RegionPlanner
from namp.training import _save


def force_first(c, index):
    # Evaluate a representative under full D12 replanning at all later steps.
    action = tuple(Hover.actions[index])
    original = RegionPlanner._choose_action

    def choose(p, graph, step, passes, credits):
        decision = original(p, graph, step, passes, credits)
        if step:
            return decision
        assert action in p.root_predictions
        return replace(decision, action=action)

    with patch.object(RegionPlanner, "_choose_action", choose):
        z = run(c, "d12")
    return dict(
        case=c,
        source=z["source"],
        action=action,
        q=z["records"][0]["q"][: len(Hover.actions)],
        records=[
            {k: r[k] for k in ("action", "cpu", "wall", "calls", "reward", "stop") if k in r}
            for r in z["records"]
        ],
    )


def job(spec):
    folder, c, j = spec
    path = folder / f"return_{c}_{j}.json.gz"
    if path.exists():
        return
    z = force_first(c, j)
    _save(path, z)
    print(c, j, len(z["records"]), z["records"][-1]["stop"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    todo = ((args.folder, c, j) for c in FRESH for j in range(len(Hover.actions)))
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, todo))

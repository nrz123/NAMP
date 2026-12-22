"""Isolate changed commands without carrying the gated planner's field into the future."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight199_run import frozen
from experiments.flight200_pairs import alternative, shadow
from experiments.flight201 import ROOT, TEST, source, stopping
from experiments.flight201_run import planner
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _save

EPS = 1e-6


def replacements(step):
    actions = {}
    ref = step["fixed"]["action"]
    for arm, r in sorted(step.items()):
        if np.max(np.abs(np.subtract(r["action"], ref))) > EPS:
            actions.setdefault(tuple(r["action"]), []).append(arm)
    return actions


def job(spec):
    folder, root, c = spec
    path = folder / f"actions_{c}.json.gz"
    if path.exists():
        return
    results = []
    for k, log in enumerate(read(folder / f"same_{c}.json.gz")):
        p, _ = planner(root, c, k, "fixed")
        episode = []
        for step in log:
            alternatives = []
            for a, arms in replacements(step).items():
                other = shadow(p)
                with stopping(arms[0]):
                    d, r = measure(other, "post")
                assert d.action == a and r["calls"] == step[arms[0]]["calls"]
                successor = other.boundary._states[other.root_predictions[a]]
                alternatives.append((a, arms, successor, [r["calls"], r["cpu"]]))
            d, r = measure(p, "post")
            assert (
                list(d.action) == step["fixed"]["action"]
                and r["calls"] == step["fixed"]["calls"]
            )
            changes = [
                dict(arms=arms, cost=cost, branch=alternative(p, a, x))
                for a, arms, x, cost in alternatives
            ]
            episode.append(dict(cost=[r["calls"], r["cpu"]], changes=changes))
            p.execute(d)
        results.append(episode)
    _save(path, results)
    print(c, sum(len(step["changes"]) for log in results for step in log), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    preload()
    for g in ("a", "b"):
        frozen(source(g))
    with get_context("fork").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, args.root, c) for c in TEST]))

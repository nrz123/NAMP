"""Replan five policies at the same states. Replace one action, then resume fixed."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight200_pairs import alternative, shadow
from experiments.flight201_actions import EPS
from experiments.flight201_run import observed, planner
from experiments.flight202 import MODES, ROOT, TEST, source, stopping
from experiments.flight202_run import frozen, protocol
from experiments.hover181_warm import preload
from namp.training import _save


def compare(p, order):
    clones = {arm: shadow(p) for arm in MODES if arm != "fixed"}
    clones["fixed"] = p
    rows = {}
    successors = {}
    for arm in order:
        other = clones[arm]
        with stopping(arm):
            decision, r = observed(other)
        rows[arm] = r
        if arm == "fixed":
            chosen = decision
        successors[decision.action] = other.boundary._states[
            other.root_predictions[decision.action]
        ]

    # One continuation per unique changed command. Do not carry the alternative
    # planner's value writes into the following decisions.
    changes = {}
    for arm in MODES[1:]:
        a = tuple(rows[arm]["action"])
        if np.max(np.abs(np.subtract(a, chosen.action))) > EPS:
            changes.setdefault(a, []).append(arm)
    trials = [
        dict(arms=arms, branch=alternative(p, a, successors[a])) for a, arms in changes.items()
    ]
    p.execute(chosen)
    return dict(plans=rows, trials=trials)


def job(spec):
    root, c = spec
    path = root / f"same_{c}.json.gz"
    if path.exists():
        return
    runs = []
    for k in (2, 1, 0):
        p, digest = planner(root, c, k, "fixed")
        env = p.boundary.env
        seq = []
        while not env.event(env.s) and env.steps < env.limit:
            order = np.roll(MODES, (c + k + env.steps) % len(MODES)).tolist()
            seq.append(compare(p, order))
        runs.append(dict(k=k, checkpoint=digest, log=seq, event=env.event(env.s)))
    _save(path, runs[::-1])
    print(
        c,
        sum(len(run["log"]) for run in runs),
        sum(len(x["trials"]) for run in runs for x in run["log"]),
        flush=True,
    )


def run(root, workers, seeds=TEST):
    root.mkdir(exist_ok=True, parents=True)
    preload()
    with protocol():
        for g in ("a", "b"):
            frozen(source(g))
        with get_context("fork").Pool(workers) as pool:
            list(pool.imap_unordered(job, [(root, c) for c in seeds]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.root, args.workers)

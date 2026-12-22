"""Matched interventions and bounded action menus at coarse-only contacts."""

import argparse
import gc
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import flags, measure
from experiments.flight199_run import capture
from experiments.flight200_pairs import alternative, first_goal, intervention, shadow
from experiments.flight203 import ROOT
from experiments.flight203_feasible import TEST
from experiments.flight203_run import frozen, planner
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _save
from scenarios.flight203 import TASKS

OPTIONS = ("zero", "off", "fine")


def sample(records):
    # One random strict state per seed, then <=32 seeds, blind to outcome.
    rng = np.random.default_rng(203)
    selected = []
    for c in TEST:
        states = [(c, t, i) for t in TASKS for i in records[c, t]]
        if states:
            selected.append(states[int(rng.integers(len(states)))])
    return {selected[j] for j in rng.permutation(len(selected))[:32]}


def single(p):
    b = shadow(p)
    b.c = replace(b.c, max_scales=1)
    d, r = measure(b, "post")
    assert not any(r["paths"])
    return r, b.boundary._states[b.root_predictions[d.action]]


def check(spec):
    folder, root, c, task, arm, menu = spec
    path = folder / f"{c}_{task}_{arm}_pairs.json.gz"
    if path.exists():
        return
    episode = read(folder / f"{c}_{task}_{arm}.json.gz")
    p, digest = planner(root, c, task, arm)
    assert digest == episode["checkpoint"]
    steps = [i for i, r in enumerate(episode["log"]) if flags(r)["extra"]]
    output = []
    costs = []
    for i in range(max(steps) + 1):
        rec = episode["log"][i]
        if i in steps:
            options = {a: intervention(p, a) for a in ("zero", "off")}
            options["fine"] = single(p)
            d, r, parts = capture(p, "post", all_passes=True)
            hit = first_goal(parts)
            branches = {d.action: None}
            effects = {}
            for label, (x, y) in options.items():
                a = tuple(x["action"])
                if a not in branches:
                    branches[a] = alternative(p, a, y)
                effects[label] = dict(**x, branch=branches[a])
            trials = [alternative(p, a) for a in p.actions] if (c, task, i) in menu else []
            output.append(dict(step=i, goal=hit, effects=effects, trials=trials))
        else:
            d, r = measure(p, "post")
        costs.append([r["calls"], r["cpu"]])
        for key in ("action", "q", "v", "contacts", "calls", "exact", "centers", "paths"):
            np.testing.assert_equal(r[key], rec[key])
        p.execute(d)
        assert np.array_equal(p.boundary.env.s, rec["state"])
    _save(path, dict(records=output, costs=costs))
    print(c, task, arm, len(output), sum(bool(x["trials"]) for x in output), flush=True)


def run(folder, root, arm, workers):
    preload()
    for g in ("a", "b"):
        frozen(root, g, arm == "pre")
    records = {}
    jobs = []
    for c in TEST:
        for task in TASKS:
            e = read(folder / f"{c}_{task}_{arm}.json.gz")
            records[c, task] = [i for i, r in enumerate(e["log"]) if flags(r)["strict"]]
            if any(flags(r)["extra"] for r in e["log"]):
                jobs.append((folder, root, c, task, arm))
    menu = sample(records)
    jobs.sort(key=lambda x: not any(z[:2] == x[2:4] for z in menu))
    print("episodes,menus", len(jobs), len(menu), flush=True)
    gc.collect()
    gc.freeze()
    with get_context("fork").Pool(workers) as pool:
        list(pool.imap_unordered(check, [(*j, menu) for j in jobs]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=("pre", "post"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.folder, args.root, args.arm, args.workers)

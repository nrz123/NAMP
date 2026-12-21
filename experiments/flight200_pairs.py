"""Pair controls at the same state and isolate the effect of replacing one command."""

import argparse
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.flight197_run import flags, measure
from experiments.flight199_run import capture
from experiments.flight200 import ROOT, TEST
from experiments.flight200_run import plan, planner, pool_run
from experiments.hover180 import read
from namp.training import _save


def shadow(p):
    """Mirror feedback.fork with immutable simulator records and array contents shared."""
    memo = {id(getattr(p, k)): {} for k in ("row_cache", "fit_cache", "chain_cache")}
    memo[id(p.C)] = p.C
    memo[id(p.legacy)] = p.legacy
    memo[id(p.tree)] = {k: copy(n) for k, n in p.tree.items()}
    if p._decision_ticket is not None:
        memo[id(p._decision_ticket)] = p._decision_ticket
    for name in ("_states", "_identities", "_points", "_local"):
        obj = getattr(p.boundary, name)
        memo[id(obj)] = obj.copy()
    return deepcopy(p, memo)


def alternative(p, action, successor=None):
    """Keep the original post-backup field. Execute only the alternate first command."""
    b = shadow(p)
    e = b.boundary.env
    a = tuple(action)
    if a not in b.root_predictions:
        # The comparison planner paid for this deterministic, wind-free prediction.
        assert successor is not None
        b.root_predictions[a] = b.boundary.register(successor)
    b._decision_ticket = replace(b._decision_ticket, action=a)
    b.execute(b._decision_ticket)
    log = []
    while e.steps < e.limit and not e.event(e.s):
        d, r = measure(b, "post")
        log.append([d.action, r["calls"], r["cpu"]])
        b.execute(d)
    return dict(log=log, event=e.event(e.s), end=e.s.copy())


def first_goal(parts):
    choices = [
        (i, j, v)
        for i, levels in enumerate(parts)
        for j, v in enumerate(levels)
        if j and v["goal"]
    ]
    i, j, v = min(choices, key=lambda a: (len(a[2]["goal"][1]), -a[2]["goal"][0]))
    return dict(iteration=i, level=j, path=v)


def intervention(p, kind):
    other = shadow(p)
    d, r = plan(other, kind)
    sim = other.boundary
    successor = sim._states[other.root_predictions[d.action]]
    x = {
        key: r[key]
        for key in (
            "q",
            "v",
            "action",
            "cpu",
            "calls",
            "blocked",
            "contacts",
            "exact",
            "centers",
        )
    }
    return x, successor


def compare(p, record):
    # First build both counterfactuals from precisely the pre-decision state.
    options = {"off": intervention(p, "off")}
    if record["moved"]:
        options["zero"] = intervention(p, "zero")
        d, r, parts = capture(p, "post", all_passes=True)
        goal = first_goal(parts)
    else:
        d, r = measure(p, "post")
        goal = None
    assert flags(r)["moved"] == record["moved"]
    for key in ("action", "q", "v", "contacts", "calls", "exact", "centers", "paths"):
        if key == "q":
            assert np.array_equal(r[key], record[key])
        elif key == "action":
            assert list(d.action) == record[key]
        else:
            assert r[key] == record[key], key
    result = dict(cost=[r["calls"], r["cpu"]], goal=goal)
    branches = {d.action: None}
    for mode, (x, successor) in options.items():
        a = tuple(x["action"])
        if a not in branches:
            branches[a] = alternative(p, a, successor)
        x["branch"] = branches[a]
        result[mode] = x
    p.execute(d)
    assert np.array_equal(p.boundary.env.s, record["state"])
    return result


def job(spec):
    folder, root, c, k, arm = spec
    path = folder / f"{c}_{k}_{arm}_pairs.json.gz"
    if path.exists():
        return
    episode = read(folder / f"{c}_{k}_{arm}.json.gz")
    p, digest = planner(root, c, k, arm)
    assert digest == episode["checkpoint"]
    out = [compare(p, r) for r in episode["log"]]
    _save(path, out)
    print(c, k, len(out), sum(x["off"]["branch"] is not None for x in out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arm", choices=["pre", "post"], default="post")
    args = ap.parse_args()
    jobs = [(args.folder, args.root, c, k, args.arm) for c in TEST for k in (2, 1, 0)]
    pool_run(jobs, job, args.root, [args.arm], args.workers)

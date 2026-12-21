"""Finite-menu check with real continuation policies at matched R200 states."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight200 import ROOT, TEST
from experiments.flight200_pairs import alternative, intervention, shadow
from experiments.flight200_run import planner, pool_run
from experiments.hover180 import read
from namp.training import _save


def group(fine, moved):
    if fine:
        return "both" if moved else "fine"
    return "coarse" if moved else "neither"


def sample(episodes):
    # Include every coarse-only decision, the first subsequent fine contact,
    # and 12 distinct flights from each other category (one random state each).
    rng = np.random.default_rng(200)
    selected = {}
    buckets = defaultdict(list)
    for (c, k), episode in sorted(episodes.items()):
        log = episode["log"]
        by = defaultdict(list)
        for t, r in enumerate(log):
            cat = group(r["fine"], r["moved"])
            by[cat].append(t)
            if cat == "coarse":
                selected[c, k, t] = "all_coarse"
        if by["coarse"]:
            j = next((t for t, r in enumerate(log) if t > by["coarse"][0] and r["fine"]), None)
            if j is not None:
                selected[c, k, j] = "next_fine"
        for cat in ("neither", "fine", "both"):
            if by[cat]:
                buckets[cat].append((c, k, int(rng.choice(by[cat]))))
    for cat, ids in buckets.items():
        for i in rng.permutation(len(ids))[:12]:
            selected.setdefault(ids[i], "sample_" + cat)
    return selected


def job(spec):
    folder, root, c, k, targets = spec
    path = folder / f"{c}_{k}_actions.json.gz"
    if path.exists():
        return
    episode = read(folder / f"{c}_{k}_post.json.gz")
    p, digest = planner(root, c, k, "post")
    assert digest == episode["checkpoint"]
    logs = []
    costs = []
    for t in range(max(targets) + 1):
        arms = {}
        if targets.get(t) == "all_coarse":
            arms = {a: intervention(p, a) for a in ("off", "zero")}
        d, r = measure(p, "post")
        costs.append((r["calls"], r["cpu"]))
        recorded = episode["log"][t]
        assert list(d.action) == recorded["action"] and np.array_equal(r["q"], recorded["q"])
        if t in targets:
            records = [alternative(p, a) for a in p.actions]
            assert len(records) == 17
            retest = {}
            if arms:
                b = shadow(p)
                seed = 20000000 + 1000 * c + 100 * k + t
                b.boundary.env.resample_future(seed)
                retest = dict(seed=seed, full=alternative(b, d.action))
                for label, (other, y) in arms.items():
                    retest[label] = dict(
                        action=other["action"],
                        cost=[other["calls"], other["cpu"]],
                        trial=alternative(b, other["action"], y),
                    )
            logs.append(dict(step=t, subset=targets[t], trials=records, retest=retest))
        p.execute(d)
    _save(path, dict(records=logs, costs=costs))
    print(c, k, len(logs), flush=True)


def jobs(folder, root):
    episodes = {(c, k): read(folder / f"{c}_{k}_post.json.gz") for c in TEST for k in range(3)}
    cases = defaultdict(dict)
    for (c, k, t), label in sample(episodes).items():
        cases[c, k][t] = label
    return [
        (folder, root, c, k, targets)
        for (c, k), targets in sorted(cases.items(), key=lambda x: -len(x[1]))
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    pool_run(jobs(args.folder, args.root), job, args.root, ["post"], args.workers)

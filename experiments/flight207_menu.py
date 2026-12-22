"""Blind state selection, exact finite action menus and new common-wind retests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight200_pairs import alternative, intervention
from experiments.flight200_run import plan
from experiments.flight203_pairs import single
from experiments.flight207 import ROOT, TEST
from experiments.flight207_pairs import task
from experiments.flight207_run import MODES, clean, planner, prepare
from experiments.flight207_shadow import copies
from experiments.hover180 import read
from namp.training import _save
from scenarios.flight203 import TASKS

STRATA = ("coarse", "hit", "neither")


def sample(labels):
    """Only stratum, task and step enter. Each seed contributes at most once per stratum."""
    rng = np.random.default_rng(207)
    selected = []
    for group in STRATA:
        for parity in (1, 0):
            pool = []
            for c in TEST:
                if c % 2 != parity:
                    continue
                states = [
                    (c, t, i, group)
                    for t in TASKS
                    for i, k in enumerate(labels[c, t])
                    if k == group
                ]
                if states:
                    pool.append(states[int(rng.integers(len(states)))])
            selected.extend(pool[j] for j in rng.permutation(len(pool))[:16])
    return selected


def winds(c, t, i):
    # Disjoint from training & test wind keys, independent of flight outcomes.
    origin = 20700000 + ((c - TEST.start) * len(TASKS) + list(TASKS).index(t)) * 100 + i * 4
    return (origin + 1, origin + 2, origin + 3)


def rollout(p, options):
    """Share one suffix per distinct command; record exactly one cost per actual plan."""
    values = []
    indices = []
    memo = {}
    for action, successor in options:
        a = tuple(action)
        if a not in memo:
            if len(values) and not len(values) % 4:
                clean()
            memo[a] = len(values)
            values.append(alternative(p, a, successor))
        indices.append(memo[a])
    return dict(indices=indices, values=values)


@copies()
def check(spec):
    folder, root, c, t, i, k = spec
    path = folder / f"{c}_{t}_{i}_menu.json.gz"
    if path.exists():
        return
    clean()
    p, digest = planner(root, c, t, "full")
    f = read(folder / f"{c}_{t}_full.json.gz")
    assert f["checkpoint"] == digest
    pair = read(folder / f"{c}_{t}_pairs.json.gz")[i]
    assert pair["group"] == k
    bills = []
    for j in range(i + 1):
        if i == j:
            effects = {
                a: (single(p) if a == "fine" else intervention(p, a)) for a in pair["probes"]
            }
            for name, (x, _) in effects.items():
                for key in ("q", "v", "action", "calls", "contacts"):
                    np.testing.assert_equal(x[key], pair["probes"][name][key])
                bills.append([x["calls"], x["cpu"]])
        d, r = plan(p)
        ref = f["log"][j]
        for key in ("q", "v", "action", "calls", "paths", "contacts"):
            np.testing.assert_equal(r[key], ref[key])
        bills.append([r["calls"], r["cpu"]])
        if i != j:
            p.execute(d)
            assert np.array_equal(p.boundary.env.s, ref["state"])
    options = [(d.action, None)] + [(r["action"], s) for r, s in effects.values()]
    # The first scoring set includes 17 primitive actions and all proposed controls.
    base = rollout(p, [(a, None) for a in p.actions] + options)
    trials = []
    for seed in winds(c, t, i):
        p.boundary.env.resample_future(seed)
        trials.append(dict(wind=seed, **rollout(p, options)))
    _save(
        path,
        dict(
            seed=c,
            task=t,
            step=i,
            group=k,
            checkpoint=digest,
            costs=bills,
            names=["full", *effects],
            base=base,
            repeats=trials,
        ),
    )
    print(c, t, i, k, "menu", len(base["values"]), flush=True)


def run(folder, root, workers, only_menus):
    folder.mkdir(exist_ok=True, parents=True)
    prepare(root, MODES)
    inputs = [(folder, root, c, t) for c in TEST for t in TASKS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        if not only_menus:
            list(pool.map(task, inputs))
        labels = {
            (c, t): [r["group"] for r in read(folder / f"{c}_{t}_pairs.json.gz")]
            for _, _, c, t in inputs
        }
        chosen = sample(labels)
        print("selected", len(chosen), flush=True)
        chosen.sort(key=lambda x: x[2])
        list(pool.map(check, [(folder, root, *r) for r in chosen]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-menus", action="store_true")
    args = ap.parse_args()
    run(args.folder, args.root, args.workers, args.only_menus)

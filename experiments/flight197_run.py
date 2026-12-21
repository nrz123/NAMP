"""Frozen paired trials and isolated re-planning at observed anchor contacts."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import CONFIG, DISTANCES, ROOT, TEST, Flight, Limited, setup
from experiments.hover180 import read
from experiments.hover181 import LIMIT, decide, stream
from experiments.hover181_warm import preload
from namp import regression, search
from namp.attention import AttentionPriorC
from namp.feedback import fork
from namp.graph import GOAL
from namp.mapped import MappedView
from namp.training import _identity, _restore, _save

ARMS = ("fine", "uniform", "angular", "random", "pre", "net", "post", "neutral")
CONTROLS = ARMS[1:4]
ANGULAR = np.array([0] * 3 + [1] * 3 + [0] * 3 + [1] * 3)


def checkpoint(root, c, arm):
    folder = root / stream(c)
    if arm in ("pre", "net"):
        state = read(folder / "imported.json.gz")
        if arm == "net":
            state["weights"] = read(folder / "learned.json.gz")["weights"]
        return state
    return read(folder / "learned.json.gz")


@contextmanager
def directions(arm, seed, t):
    # Recreate the identical exogenous sequence for a paired shadow.
    rng = np.random.default_rng([197, seed, t])
    choose = search.choose_direction

    def fixed(p, g, z):
        credit = choose(p, g, z)
        if arm == "uniform":
            step = np.ones(12, dtype=int)
        elif arm == "angular":
            step = ANGULAR
        else:
            assert arm == "random"
            step = rng.permutation(ANGULAR)
        assert np.all(g.exp + step <= p.c.max_exp)
        return replace(credit, direction=step, reference=None)

    with patch.object(search, "choose_direction", fixed):
        yield


@contextmanager
def neutralize(p):
    # Keep absorbing topology and explicit physical terminal labels. Change only
    # the return of a positive *regional* anchor in a non-fine view.
    original = MappedView.anchor

    def neutral(view, point):
        value = original(view, point)
        return 0.0 if value == 1 and max(view.width) > 1 else value

    with (
        patch.object(p.regions, "anchor_batch", None),
        patch.object(MappedView, "anchor", neutral),
    ):
        yield


def measure(p, arm, *, mask=False):
    e = p.boundary.env
    e.begin()
    cold = p.start_cost if e.steps == 0 else 0.0
    saved = []
    backup = regression.coarse_to_fine

    def record(planner, levels):
        result = backup(planner, levels)
        chains = {g: z for (g, _), z in planner.chain_cache.items()}
        part = []
        for g in levels:
            z = chains[g]
            mass = z["events"].get(GOAL, 0.0)
            root = g.regions.anchor(g.points[g.root]) == 1
            inferred = (
                any(g.rows[i][z["selected"][i]].inferred for layer in z["paths"] for i in layer)
                if mass
                else False
            )
            part.append([mass, root, len(z["paths"]), inferred])
        saved.append((part, planner.increment.targets))
        return result

    with (
        directions(arm, e.seed, e.steps) if arm in CONTROLS else nullcontext(),
        neutralize(p) if mask else nullcontext(),
        patch.object(regression, "coarse_to_fine", record),
    ):
        a, d, _, stop, cpu, _ = decide(e, p, None, None, LIMIT - cold)
    if stop:
        raise RuntimeError((e.seed, e.steps, arm, stop))
    n = e.calls - e.steps - e.start_calls
    assert len(saved) == len(d.passes)
    q = np.array([v for _, v in d.candidates[: len(e.actions)]])
    assert np.isfinite(q).all() and len(q) == 17
    # The targets dictionary spans all passes, including physical extra candidates.
    # No extra dynamics, and no new entries in the planner's value or event tables.
    sim = p.boundary
    outcomes = set(saved[-1][1].values())
    exact = any(sim.event(k) == 1 for k in outcomes)
    centers = any(e.event(sim.frame.physical(sim.point(k))) == 1 for k in outcomes)
    return d, dict(
        cpu=cpu + cold,
        calls=n,
        action=a,
        q=q,
        exact=exact,
        centers=centers,
        v=[s["after"] for s in d.passes],
        paths=[s["path"] for s in d.passes],
        contacts=[s for s, _ in saved],
    )


def flags(r):
    layers = r["contacts"]
    fine = any(p[0][0] > 0 for p in layers)
    upper = [entry for part in layers for entry in part[1:] if entry[0] > 0]
    moved = any(not x[1] for x in upper)
    return dict(
        fine=fine,
        coarse=bool(upper),
        projected=any(x[1] for x in upper),
        moved=moved,
        extra=moved and not fine,
        strict=moved and not (fine or r["exact"] or r["centers"] or any(x[1] for x in upper)),
        inferred=any(x[3] for x in upper if not x[1]),
    )


def comparison(r, s):
    return dict(
        dv=s["v"][-1] - r["v"][-1],
        dq=max(abs(s["q"] - r["q"])),
        best=int(s["q"].argmax()) != int(r["q"].argmax()),
        changed=bool(np.max(np.abs(np.subtract(s["action"], r["action"]))) > 1.0e-6),
        null_action=s["action"],
        null_q=s["q"],
        null_v=s["v"],
        cpu=s["cpu"],
        calls=s["calls"],
    )


def coast(seed, distance):
    e = Flight(seed, distance)
    while not e.event(e.s) and e.steps < e.limit:
        e.step(np.zeros(4))
    return dict(steps=e.steps, event=e.event(e.s), end=e.s)


def run(seed, distance, arm, root=ROOT, audit=True):
    e = Limited(seed, distance)
    p = setup(e, fine=arm == "fine")
    initial = e.s.copy()
    state = checkpoint(root, seed, arm)
    _restore(p, state, _identity(p))
    p.branch += 1
    assert not p.explore
    logs = []
    test = audit and arm not in ("fine", "neutral", "net")
    while not e.event(e.s) and e.steps < e.limit:
        shadow = fork(p) if test else None
        d, r = measure(p, arm, mask=arm == "neutral")
        r.update(flags(r))
        if test and r["coarse"]:
            alt, s = measure(shadow, arm, mask=True)
            r.update(counter=comparison(r, s))
        if arm == "post" and not e.steps:
            # Compare C alone on the exact same first chain, prior to PUCT.
            old = AttentionPriorC(12, CONFIG.c_window, CONFIG.seed)
            old.restore_weights(checkpoint(root, seed, "pre")["weights"])
            credit = d.credits[0]
            options = search.candidates(p, np.zeros(12, dtype=int))
            r["prior"] = []
            for net in (old, p.C):
                values = net.prior(credit.matrix, heads=credit.heads).detach().numpy()
                r["prior"].append(
                    dict(prob=values, best=options[values.argmax()], mean=values @ options)
                )
        p.execute(d)
        r.update(state=e.s.copy(), event=e.event(e.s))
        logs.append(r)
    return dict(
        seed=seed,
        distance=distance,
        arm=arm,
        group=stream(seed),
        start=initial,
        goal=e.goal,
        h=p.boundary.frame.h,
        origin=p.boundary.frame.origin,
        coast=coast(seed, distance),
        steps=e.steps,
        event=e.event(e.s),
        records=logs,
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, root, seed, k, a = spec
    path = folder / f"{seed}_{k}_{a}.json.gz"
    if not path.exists():
        z = run(seed, DISTANCES[k], a, root)
        _save(path, z)
        print(
            seed,
            k,
            a,
            z["steps"],
            z["event"],
            sum(r["strict"] for r in z["records"]),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--cases", nargs="+", type=int, default=TEST)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.folder, args.root, c, k, a)
        for c in args.cases
        for k in range(3)
        for a in args.arms
    ]
    np.random.default_rng(197).shuffle(jobs)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=12) as pool:
        list(pool.imap_unordered(job, jobs))

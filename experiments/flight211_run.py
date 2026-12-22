"""One common-state ranking probe per case, then independent closed-loop test flights."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight211 import (
    ARMS,
    BANKS,
    CAP,
    EXTRA,
    GROUPS,
    LIMIT,
    SOURCE,
    TEST,
    config,
    load,
    make,
)
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import RegionPlanner
from namp.candidate import source
from namp.domain import Grid
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS, Flight


def trace(p, d, arm):
    n = len(p.actions)
    first = d.passes[p.c.value_iterations - 1]
    chunks = d.passes[p.c.value_iterations - 1 :]
    assert len(chunks) <= EXTRA[arm] + 1
    assert [a for a, _ in d.candidates[:n]] == p.actions
    requests = []
    for before, after in zip(chunks, chunks[1:]):
        kind, action, prior = before["request"]
        assert after["target"] == action
        requests.append([kind, action, prior, after["outcome"]])
    sim = p.boundary
    view = p.regions.view(p.fine_exp)
    try:
        # Match final_control's eligibility without predicting any new outcome.
        mask = []
        for a in p.actions:
            t = p.root_predictions[a]
            mask.append(int(sim.event(t) >= 0 and view.anchor(sim.point(t)) != -1.0))
        selected = source(p, d.action)
    finally:
        p.regions.release_queries()
    return dict(
        pre=first["initial_q"],
        post=[q for _, q in d.candidates[:n]],
        inherited=first["initial_inherited"],
        mask=mask,
        requests=requests,
        preview=first.get("preview"),
        selected_source=selected,
        left=sum(x > 0 for x in d.passes[-1]["pending"]),
    )


def flight(seed, task, arm, phase):
    base, info = BANKS[arm]
    p = make(seed, task, arm, RegionPlanner)
    assert _identity(p) == _identity(base) and p.c == config(arm) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    fingerprint = _digest([e.s, e.wind, e.goal, p.boundary.frame.origin, p.boundary.frame.h])
    caps = Grid(p.boundary.frame, Flight.state_domain).axes
    log = []
    while e.steps < e.limit and not e.event(e.s):
        d, r = measure(p, "post")
        assert 0 < r["calls"] <= CAP and 0 < r["cpu"] <= LIMIT
        for path in r["paths"]:
            assert not any(exp[i] > n for exp in path for i, n in caps.items())
        extra = trace(p, d, arm)
        assert np.isfinite(extra["pre"]).all() and np.isfinite(extra["post"]).all()
        fine = any(levels[0][0] > 0 for levels in r["contacts"])
        coarse = any(z[0] > 0 for levels in r["contacts"] for z in levels[1:])
        moved = any(z[0] > 0 and not z[1] for levels in r["contacts"] for z in levels[1:])
        p.execute(d)
        log.append(
            dict(
                cpu=r["cpu"],
                calls=r["calls"],
                fine=fine,
                coarse=coarse,
                moved=moved,
                over=0,
                merged=sum(
                    exp[i] == n for path in r["paths"] for exp in path for i, n in caps.items()
                ),
                paths=r["paths"],
                contacts=r["contacts"],
                action=d.action,
                state=e.s.copy(),
                **extra,
            )
        )
        if phase == "probe":
            break
    assert sum(r["calls"] for r in log) == e.calls - e.steps
    return dict(
        seed=seed,
        group=stream(seed),
        task=task,
        arm=arm,
        checkpoint=info["state_sha256"],
        env=fingerprint,
        event=e.event(e.s),
        hits=p.metrics["restored_puct_context_hits"],
        limits=list(caps.values()),
        log=log,
    )


def case(job):
    folder, seed, task, arms = job
    shift = ((seed - TEST.start) // 2 + list(TASKS).index(task)) % len(arms)
    order = arms[shift:] + arms[:shift]
    gc.collect()
    results = {}
    for arm in order:
        path = folder / arm / f"{seed}_{task}.json.gz"
        if path.exists():
            row = read(path)
            assert row["checkpoint"] == BANKS[arm][1]["state_sha256"]
        else:
            try:
                row = flight(seed, task, arm, folder.name)
            except RuntimeError as error:
                # Keep the hard planning timer. Finish other cases even if a
                # worker reaches its CPU ceiling. No partial state is reused.
                data = error.args[0] if error.args else None
                if not (isinstance(data, tuple) and len(data) == 4 and data[3] == "cpu"):
                    raise
                print("CPU cutoff", seed, task, arm, data[1], flush=True)
                return (seed, task, arm, data[1])
            _save(path, row)
        results[arm] = row
    assert len({r["env"] for r in results.values()}) == 1
    if folder.name == "probe":
        assert len({_digest(r["log"][0]["pre"]) for r in results.values()}) == 1
    print(folder.name, seed, task, *(results[a]["event"] for a in arms), flush=True)


def run(root, phase, arms, groups, workers):
    folder = root / phase
    for arm in arms:
        (folder / arm).mkdir(exist_ok=True, parents=True)
    preload()
    gc.set_threshold(30000, 200, 200)
    for group in groups:
        if phase == "probe":
            base = load(SOURCE / group, "control")
            for arm in arms:
                BANKS[arm] = base
            del base
        else:
            for arm in arms:
                BANKS[arm] = load(root / arm / group, arm)
                gc.collect()
        print("loaded", phase, group, *arms, flush=True)
        gc.collect()
        gc.freeze()
        try:
            gc.set_threshold(30000, 200, 200)
            jobs = [(folder, c, t, arms) for c in TEST if stream(c) == group for t in TASKS]
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("fork")
            ) as pool:
                cutoffs = [r for r in pool.map(case, jobs) if r is not None]
            if cutoffs:
                _save(folder / f"cutoffs_{group}.json.gz", cutoffs)
                # Retest the complete affected flight in isolation with exactly
                # the same planning cap. A second cutoff is a hard failure.
                for seed, task, _, _ in cutoffs:
                    if case((folder, seed, task, arms)) is not None:
                        raise RuntimeError(("repeated CPU cutoff", seed, task))
        finally:
            gc.unfreeze()
            BANKS.clear()
            gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    run(
        a.folder,
        "probe" if a.probe else "trials",
        tuple(dict.fromkeys(a.arms)),
        a.groups,
        a.workers,
    )

"""R212 frozen evaluation. A task owns one restored tree and never updates it."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight212 import (
    ARMS,
    BANKS,
    CAP,
    GROUPS,
    LIMIT,
    ROOT,
    SOURCE,
    TEST,
    Frozen,
    config,
    load,
    make,
)
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.candidate import source
from namp.domain import Grid
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS, Flight


def trace(p, d, arm):
    n = len(p.actions)
    first = d.passes[p.c.value_iterations - 1]
    chunks = d.passes[p.c.value_iterations - 1 :]
    assert len(chunks) <= 3 + 1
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
    p = make(seed, task, arm, Frozen)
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
                parts=p.root_parts,
                executed_score=p.final_score,
                audit=dict(p.regions.signed.counts),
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


def run_stream(job):
    root, phase, group, arm, subset, shards = job
    folder = root / phase / arm
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(seed, task) for seed in TEST if stream(seed) == group for task in TASKS]
    jobs = jobs[subset::shards]
    if all((folder / f"{c}_{t}.json.gz").exists() for c, t in jobs):
        return []
    gc.disable()
    base = SOURCE if phase == "probe" else root / arm
    BANKS[arm] = load(base / group, arm)
    print("loaded", phase, arm, group, subset, flush=True)
    gc.collect()
    gc.freeze()
    cuts = []
    try:
        for seed, task in jobs:
            dest = folder / f"{seed}_{task}.json.gz"
            if dest.exists():
                assert read(dest)["checkpoint"] == BANKS[arm][1]["state_sha256"]
                continue
            gc.collect()
            try:
                d = flight(seed, task, arm, phase)
            except RuntimeError as err:
                info = err.args[0]
                if not (isinstance(info, tuple) and len(info) == 4 and info[-1] == "cpu"):
                    raise
                cuts.append((arm, seed, task, info[1]))
                issue = folder / f"{seed}_{task}.cutoff"
                with issue.open("a") as f:
                    print(info[1], file=f)
                print("cutoff", arm, seed, task, info[1], flush=True)
                continue
            _save(dest, d)
            print(phase, arm, seed, task, d["event"], len(d["log"]), flush=True)
    finally:
        BANKS.clear()
        gc.unfreeze()
        gc.collect()
    return cuts


def run(root, phase, arms, groups, workers, shards=1):
    preload()
    gc.disable()
    jobs = [(root, phase, g, a, j, shards) for j in range(shards) for g in groups for a in arms]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        cuts = [x for results in pool.map(run_stream, jobs) for x in results]
    if cuts:
        print("Retain all first attempts. Incomplete cases:", cuts, flush=True)
        for job in jobs:
            if any(a == job[3] and stream(c) == job[2] for a, c, _, _ in cuts):
                if run_stream(job):
                    raise RuntimeError("repeated CPU cutoff")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if min(args.workers, args.shards) < 1:
        ap.error("positive workers and shards required")
    run(
        args.folder,
        "probe" if args.probe else "trials",
        tuple(dict.fromkeys(args.arms)),
        tuple(dict.fromkeys(args.groups)),
        args.workers,
        args.shards,
    )

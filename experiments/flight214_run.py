"""R214 frozen evaluation. A task owns one restored tree and never updates it."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight212_run import trace
from experiments.flight213_run import Geometry
from experiments.flight214 import (
    ARMS,
    BANKS,
    CAP,
    GROUPS,
    LIMIT,
    ROOT,
    TEST,
    Frozen,
    config,
    load,
    make,
)
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.domain import Grid
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS, Flight


def flight(seed, task, arm):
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
        p.observe_backup = audit = Geometry(p)
        d, r = measure(p, "post")
        assert len(audit.rows) == len(d.passes)
        del p.observe_backup
        assert 0 < r["calls"] <= CAP and 0 < r["cpu"] <= LIMIT
        for path in r["paths"]:
            assert not any(exp[i] > n for exp in path for i, n in caps.items())
        extra = trace(p, d, arm)
        assert np.isfinite(extra["pre"]).all() and np.isfinite(extra["post"]).all()
        fine = any(levels[0][0] > 0 for levels in r["contacts"])
        coarse = any(z[0] > 0 for levels in r["contacts"] for z in levels[1:])
        moved = any(z[0] > 0 and not z[1] for levels in r["contacts"] for z in levels[1:])
        loops = [p.row_cache[p.plan_root, a].stopped for a in p.actions]
        stopped = p.row_cache[p.plan_root, d.action].stopped
        blend = d.verification["blend"]
        safe = extra["mask"]
        live = [ok and not stop for ok, stop in zip(safe, loops, strict=True)]
        if p.filter_self_loops:
            extra["mask"] = list(map(int, live))
            assert stopped == all(loops) == bool(blend.get("all_stopped"))
            assert not any(
                p.row_cache[p.plan_root, tuple(row[1])].stopped for row in extra["requests"]
            )
            if any(live):
                assert (
                    p.final_score >= max(q for q, ok in zip(extra["post"], live) if ok) - 1e-10
                )
                assert p.boundary.event(p.root_predictions[d.action]) >= 0
        p.execute(d)
        log.append(
            dict(
                geometry=audit.rows,
                loops=loops,
                stopped=stopped,
                blend=blend,
                safe=safe,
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


def trial(job):
    root, arm, seed, task = job
    folder = root / "trials" / arm
    dest = folder / f"{seed}_{task}.json.gz"
    if dest.exists():
        assert read(dest)["checkpoint"] == BANKS[arm][1]["state_sha256"]
        return True
    gc.collect()
    try:
        data = flight(seed, task, arm)
    except RuntimeError as err:
        info = err.args[0]
        if not (isinstance(info, tuple) and len(info) == 4 and info[-1] == "cpu"):
            raise
        with dest.with_suffix("").with_suffix(".cutoff").open("a") as f:
            print(info[1], file=f)
        print("cutoff", arm, seed, task, info[1], flush=True)
        return False
    _save(dest, data)
    print("trial", arm, seed, task, data["event"], len(data["log"]), flush=True)
    return True


def run(root, arm, group, workers):
    # Shared parent tree, private nodes/weights for each episode. No test feedback.
    preload()
    gc.disable()
    folder = root / "trials" / arm
    folder.mkdir(parents=True, exist_ok=True)
    BANKS[arm] = load(root / arm / group, arm)
    gc.collect()
    gc.freeze()
    jobs = [(root, arm, c, t) for c in TEST if stream(c) == group for t in TASKS]
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            done = list(pool.map(trial, jobs))
            missing = [job for job, ok in zip(jobs, done, strict=True) if not ok]
            print("initial", arm, group, sum(done), len(jobs), flush=True)
            if missing:
                # Replay whole interrupted episodes at the exact same limits.
                retried = list(pool.map(trial, missing))
                missing = [job for job, ok in zip(missing, retried, strict=True) if not ok]
        for job in missing:
            trial(job)
        total = sum((folder / f"{c}_{t}.json.gz").exists() for _, _, c, t in jobs)
        print("complete", arm, group, total, len(jobs), flush=True)
    finally:
        gc.unfreeze()
        BANKS.clear()
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("positive workers required")
    for group in args.groups:
        for arm in args.arms:
            run(args.folder, arm, group, args.workers)

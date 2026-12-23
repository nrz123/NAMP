"""R213 frozen evaluation. A task owns one restored tree and never updates it."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight212_run import trace
from experiments.flight213 import (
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
from namp.search import chain_span
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS, Flight


class Geometry:
    """Inspect actual graph roots and chain spans inside the planning budget."""

    def __init__(self, p):
        self.p = p
        self.rows = []

    def __call__(self, levels, graph, phase):
        if phase != "begin" or graph is not levels[-1]:
            return
        b = self.p.boundary
        x = tuple(b.env.feat(b.env.s))
        chains = {g: z for (g, _), z in self.p.chain_cache.items()}
        row = []
        span = None
        prev = None
        for g in levels:
            k = g.points[g.root]
            lo, hi = g.regions.bounds(k)
            outside = sum(not (a <= z < u) for a, z, u in zip(lo, x, hi, strict=True))
            xyz = any(not (lo[j] <= x[j] < hi[j]) for j in range(3))
            centered = not any(k) and b.frame.origin == x
            if self.p.center_on_state:
                assert centered and not outside
            if span is not None:
                for n, delta in zip(span, g.exp - prev, strict=True):
                    assert delta == 0 or n > 1 << int(delta)
            span = chain_span(g, chains[g])
            row.append([int(centered), outside, int(xyz), span])
            prev = g.exp
        self.rows.append(row)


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
        p.execute(d)
        log.append(
            dict(
                geometry=audit.rows,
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


def run_stream(job):
    root, phase, group, arm, subset, shards = job
    folder = root / phase / arm
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(seed, task) for seed in TEST if stream(seed) == group for task in TASKS]
    jobs = jobs[subset::shards]
    if all((folder / f"{c}_{t}.json.gz").exists() for c, t in jobs):
        return []
    gc.disable()
    if arm not in BANKS:
        BANKS[arm] = load(root / arm / group, arm)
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
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if min(args.workers, args.shards) < 1:
        ap.error("positive workers and shards required")
    run(
        args.folder,
        "trials",
        tuple(dict.fromkeys(args.arms)),
        tuple(dict.fromkeys(args.groups)),
        args.workers,
        args.shards,
    )

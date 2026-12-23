"""One frozen trajectory protocol, with optional signed, geometry and action audits."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight209 import GROUPS
from experiments.hover180 import CAP, read
from experiments.hover181 import LIMIT, stream
from experiments.hover181_warm import preload
from namp.candidate import source
from namp.domain import Grid
from namp.search import chain_span
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS, Flight


def trace(p, d, arm):
    n = len(p.actions)
    first = d.passes[p.c.value_iterations - 1]
    chunks = d.passes[p.c.value_iterations - 1 :]
    assert len(chunks) <= p.c.root_extra_iterations + 1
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


def _check_action(p, d, extra):
    """Check R214's live action mask independently of immediate failures."""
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
            assert p.final_score >= max(q for q, ok in zip(extra["post"], live) if ok) - 1e-10
            assert p.boundary.event(p.root_predictions[d.action]) >= 0
    extra.update(loops=loops, stopped=stopped, blend=blend, safe=safe)


def evaluate_flight(
    p, seed, task, arm, study, *, probe=False, signed=True, geometry=False, actions=False
):
    """Use a private tree for each flight. Only the simulator advances between decisions."""
    base, info = study.banks[arm]
    assert _identity(p) == _identity(base) and p.c == study.config(arm) and not p.explore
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
        if geometry:
            p.observe_backup = audit = Geometry(p)
        d, r = measure(p, "post")
        if geometry:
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
        if actions:
            _check_action(p, d, extra)
        p.execute(d)
        if geometry:
            extra["geometry"] = audit.rows
        if signed:
            extra.update(
                parts=p.root_parts,
                executed_score=p.final_score,
                audit=dict(p.regions.signed.counts),
            )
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
        if probe:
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


def evaluate_shard(job, *, study, flight, probe_source=False):
    root, phase, group, arm, subset, shards = job
    folder = root / phase / arm
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(seed, task) for seed in study.test if stream(seed) == group for task in TASKS]
    jobs = jobs[subset::shards]
    if all((folder / f"{c}_{t}.json.gz").exists() for c, t in jobs):
        return []
    gc.disable()
    banks = study.banks
    if probe_source or arm not in banks:
        base = study.source if probe_source and phase == "probe" else root / arm
        banks[arm] = study.load(base / group, arm)
    print("loaded", phase, arm, group, subset, flush=True)
    gc.collect()
    gc.freeze()
    cuts = []
    try:
        for seed, task in jobs:
            dest = folder / f"{seed}_{task}.json.gz"
            if dest.exists():
                assert read(dest)["checkpoint"] == banks[arm][1]["state_sha256"]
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
        banks.clear()
        gc.unfreeze()
        gc.collect()
    return cuts


def run_shards(run_stream, root, phase, arms, groups, workers, shards=1):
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


def shard_main(run, description, root, arms, *, probes=False):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("folder", type=Path, nargs="?", default=root)
    if probes:
        ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=arms, default=arms)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if min(args.workers, args.shards) < 1:
        ap.error("positive workers and shards required")
    run(
        args.folder,
        "probe" if probes and args.probe else "trials",
        tuple(dict.fromkeys(args.arms)),
        tuple(dict.fromkeys(args.groups)),
        args.workers,
        args.shards,
    )

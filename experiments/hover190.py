"""R190. Audit the R189 direct planner. All instrumentation stays outside namp/."""

import argparse
import gc
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time_ns
from unittest.mock import patch

import numpy as np

from experiments import hover181 as trial
from experiments.hover180 import CAP, read
from experiments.hover180_run import Meter
from experiments.hover181_warm import preload
from experiments.hover184 import settings
from experiments.hover189 import CASES
from experiments.hover189 import ROOT as ARCHIVE
from namp import fine, planner, regression, search, uncertainty
from namp.attention import AttentionPriorC
from namp.diffusion import ForwardChain
from namp.direct import DirectUpdates
from namp.graph import Model
from namp.mapped import MappedView
from namp.matrix import MatrixModel
from namp.reuse import CachedModel, CachedUpdates
from namp.training import _digest, _save, training_session

ROOT = ARCHIVE.parent / "portability190"
MODES = ("base", "time", "count", "reuse", "gradient")
# Nested children take their elapsed CPU away from the calling stage.
STAGES = (
    (fine, "build", "fine_other"),
    (fine, "_fit_control", "fit_setup"),
    (fine, "minimize", "solver"),
    (fine, "_cached_row", "rows"),
    (DirectUpdates, "representatives", "rows"),
    (DirectUpdates, "predict", "pair_handling"),
    (Meter, "predict_many", "physics_batch"),
    (Meter, "predict", "physics_scalar"),
    (CachedUpdates, "model", "assemble"),
    (planner.Planner, "attach_values", "attach"),
    (MappedView, "prepare", "map_new"),
    (MatrixModel, "scores", "scores"),
    (CachedModel, "plan_select", "select"),
    (ForwardChain, "advance", "propagate"),
    (search, "choose_direction", "directions"),
    (CachedUpdates, "inputs", "c_input"),
    (AttentionPriorC, "prior", "c_inference"),
    (Model, "law_view", "coarsen"),
    (planner, "abstract_model", "coarsen"),
    (regression, "coarse_to_fine", "backup"),
    (planner.Planner, "_choose_action", "choose"),
)


@contextmanager
def timing(stats):
    stack = []

    def enter(stage):
        stack.append((stage, process_time_ns(), 0))

    def leave():
        stage, t, child = stack.pop()
        elapsed = process_time_ns() - t
        stats[stage] += elapsed - child
        if stack:
            name, start, busy = stack[-1]
            stack[-1] = name, start, busy + elapsed

    def mark(phase, info):
        if phase == "start":
            enter("gc")
        else:
            leave()

    def observe(fn, stage):
        def measured(*a, **kw):
            enter(stage)
            try:
                return fn(*a, **kw)
            finally:
                leave()

        return measured

    with ExitStack() as overrides:
        for cls, name, key in STAGES:
            fn = observe(getattr(cls, name), key)
            overrides.enter_context(patch.object(cls, name, fn))
        enter("other")
        gc.callbacks.append(mark)
        try:
            yield
        finally:
            gc.callbacks.remove(mark)
            leave()
            assert not stack


def network_key(matrix, heads):
    return (
        matrix.shape,
        matrix.indptr.tobytes(),
        matrix.indices.tobytes(),
        matrix.data.tobytes(),
        tuple(heads.tolist()),
    )


@contextmanager
def count(stats):
    solve = fine.minimize
    fit = fine._fit_control
    model = fine.model
    prior = AttentionPriorC.prior
    advance = ForwardChain.advance
    var = uncertainty.variance
    patch_model = CachedModel.patch
    builds = CachedUpdates.model
    states = set()
    designs = set()
    priors = set()

    def optimize(*a, **kw):
        answer = solve(*a, **kw)
        stats["nfev"] += int(answer.nfev)
        stats["njev"] += int(answer.njev)
        stats["solver_failed"] += int(not answer.success)
        if not answer.success:
            stats["iteration_limit"] += int(answer.nit >= 16)
            stats["abnormal"] += int("ABNORMAL" in str(answer.message))
            point = answer.x
            stats["invalid_point"] += int(
                not np.isfinite(point).all() or np.abs(point).max() > 1.0
            )
            stats["below_start"] += int(a[0](point) > a[0](np.asarray(a[1])) + 1e-12)
        return answer

    def control(rows, values):
        designs.add(tuple(r.action for r in rows))
        stats["fits"] += 1
        stats["design_rows"] += len(rows)
        return fit(rows, values)

    def forward(net, matrix, *, heads=None):
        k = network_key(matrix, heads)
        stats["prior"] += 1
        stats["prior_repeats"] += int(k in priors)
        priors.add(k)
        return prior(net, matrix, heads=heads)

    def grow(p, active, fit_groups=None):
        g = model(p, active, fit_groups)
        fixed = p.root_target is not None and p.root_target not in p.actions
        used = [
            i
            for i in range(g.n)
            if (fit_groups is None or i in fit_groups) and not (i == 0 and fixed)
        ]
        stats["fine_builds"] += 1
        stats["score_rows"] += g.n
        stats["score_used"] += len(used)
        stats["score_unused"] += g.n - len(used)
        stats["final_builds"] += int(fit_groups is None)
        return g

    def update(g, p, groups, rows, points):
        for old, new in zip(g.rows, rows):
            if len(old) > len(p.actions) and len(new) == len(p.actions):
                stats["fit_removals"] += 1
            if len(old) == len(p.actions) and len(new) > len(p.actions):
                stats["fit_insertions"] += 1
        return patch_model(g, p, groups, rows, points)

    def assemble(u, p, groups, rows, exp, points, *a, **kw):
        g = builds(u, p, groups, rows, exp, points, *a, **kw)
        if g.source_exp is None:
            stats["fine_assemblies"] += 1
            for i, rs in enumerate(rows):
                key = groups[i][0], tuple(r.action for r in rs)
                stats["same_row_set"] += int(key in states)
                states.add(key)
            stats["logical_rows"] += sum(map(len, rows))
        else:
            stats["coarse_assemblies"] += 1
        return g

    def diffuse(chain, g, selected, admit=None):
        stats["advance"] += 1
        stats["single"] += int(
            len(chain.mass) == 1
            and len(g.rows[next(iter(chain.mass))][selected[next(iter(chain.mass))]].prob) == 1
        )
        return advance(chain, g, selected, admit)

    def variance(g, i, j, *args):
        r = g.rows[i][j]
        stats["variance"] += 1
        stats["unit_equal"] += int(
            len(r.prob) == 1 and next(iter(r.prob.values())) == 1.0 and r.prob == r.validation
        )
        return var(g, i, j, *args)

    with (
        patch.object(fine, "minimize", optimize),
        patch.object(fine, "_fit_control", control),
        patch.object(fine, "model", grow),
        patch.object(CachedModel, "patch", update),
        patch.object(CachedUpdates, "model", assemble),
        patch.object(AttentionPriorC, "prior", forward),
        patch.object(ForwardChain, "advance", diffuse),
        patch.object(uncertainty, "variance", variance),
    ):
        yield
    stats["designs"] = len(designs)


def flight(c, mode):
    ref = read(ARCHIVE / f"{c}.json.gz")["data"]["long"]["direct"]
    e = Meter(c)
    cfg, cls = settings("off_all")
    with (
        patch.object(trial, "Planner", partial(cls, engine="direct", control="legacy_fit")),
        patch.object(trial, "CFG", cfg),
    ):
        p, meta = trial.setup(e, "auto")
    for k in ("h", "H", "origin", "used"):
        np.testing.assert_array_equal(meta[k], ref[k])
    records = []
    init = e.calls
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "run.gz", source=trial.snapshot(trial.stream(c))) as (
            info,
            _,
        ),
    ):
        assert (
            info["loaded"] and info["before"]["state_sha256"] == ref["source"] and not p.explore
        )
        p.branch += 1
        frozen = _digest(p.C.checkpoint_weights())
        while e.steps < e.limit and not e.event(e.s):
            i = e.steps
            start = e.calls - e.steps if i else 0
            e.ceiling = start + CAP
            stats = Counter()
            before = p.metrics.copy()
            if mode == "time":
                ctx = timing(stats)
            elif mode == "count":
                ctx = count(stats)
            elif mode in ("reuse", "gradient"):
                from experiments.hover190_probe import probe

                ctx = probe(mode)
            else:
                ctx = nullcontext()
            gc_ns = 0
            started = 0

            def pause(phase, info):
                nonlocal gc_ns, started
                if phase == "start":
                    started = process_time_ns()
                else:
                    gc_ns += process_time_ns() - started

            with ctx:
                if mode in ("base", "reuse", "gradient"):
                    gc.callbacks.append(pause)
                try:
                    a, d, _, stop, cpu, _ = trial.decide(
                        e, p, None, None, None if mode in ("time", "count") else 3.0
                    )
                finally:
                    if pause in gc.callbacks:
                        gc.callbacks.remove(pause)
                        stats.update(
                            gc=gc_ns,
                            states=len(p.boundary._states),
                            locals=len(p.boundary._local),
                            points=len(p.boundary._points),
                            regions=p.regions.box_count,
                        )
            assert not stop
            calls = e.calls - e.steps - start
            delta = p.metrics - before
            assert calls == delta["oracle_samples"] + (0 if i else init) <= CAP
            digest = _digest([d.action, d.passes, d.candidates, d.verification])
            t = process_time_ns()
            p.execute(d)
            execution = process_time_ns() - t
            if mode != "gradient":
                expected = ref["records"][i]
                assert digest == expected["decision"] and calls == expected["calls"], (
                    c,
                    i,
                    mode,
                )
                assert list(a) == expected["action"] and e.s.tolist() == expected["state"]
            if mode == "count":
                for key in (
                    "graph_patches",
                    "unchanged_graphs",
                    "index_rows_retained",
                    "chain_cache_hits",
                    "coarse_frontier_added",
                    "interpolated_points_built",
                    "sample_refinements",
                    "c_input_hits",
                    "c_input_builds",
                    "oracle_samples",
                    "batch_queries",
                    "batch_launches",
                    "fine_chain_rebuilds",
                    "complete_iterations",
                    "direct_rows",
                    "buffer_reuses",
                    "buffer_grows",
                    "continuous_proposals",
                ):
                    stats[key] = delta[key]
                assert stats["fits"] == len(p.fit_cache)
            records.append(
                dict(
                    cpu_ns=round(cpu * 1e9),
                    execute_ns=execution,
                    calls=calls,
                    decision=digest,
                    action=a,
                    state=e.s.tolist(),
                    stats=dict(stats),
                )
            )
        assert not p.C.updates and frozen == _digest(p.C.checkpoint_weights())
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    if mode == "count":
        from benchmarks.hover187 import retained

        bd = p.boundary
        records[-1]["stats"]["state_index_bytes"] = retained(
            (bd._states, bd._identities, bd._points, bd._local)
        )
    if mode != "gradient":
        assert len(records) == len(ref["records"])
    return dict(
        case=c,
        mode=mode,
        source=ref["source"],
        init=init,
        records=records,
        ok=int(e.steps == e.limit and not e.event(e.s)),
    )


def job(item):
    folder, c, mode = item
    path = folder / f"{c}_{mode}.json.gz"
    if not path.exists():
        z = flight(c, mode)
        _save(path, z)
        print(c, mode, len(z["records"]), z["ok"], flush=True)


def jobs(folder, modes):
    for c in CASES:
        # Rotate the within-start order separately across both training streams.
        offset = ((c - CASES.start) // 2 + c % 2) % len(modes)
        for k in modes[offset:] + modes[:offset]:
            yield folder, c, k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder, args.modes)))

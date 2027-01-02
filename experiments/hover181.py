"""R181 两套预算下的冻结闭环。独立于图审计，不修改 NAMP 内部实现。"""

import argparse
import signal
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np

from experiments.hover180 import CAP, CFG, FINE, snapshot
from experiments.hover180_control import optimize
from experiments.hover180_run import Exhausted, Meter
from namp.coordinates import FineFrame
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage

ROOT = Path(__file__).resolve().parents[1] / "portability181"
CASES = range(181101, 181133)
ARMS = ("base", "wide", "auto", "fine", "cem")
LIMIT = 1.5


class Deadline(Exception):
    pass


def expired(*_):
    raise Deadline


def stream(c):
    return "a" if c % 2 else "b"


def width(arm, h, H):
    if arm in ("base", "fine"):
        return h
    if arm == "wide":
        return np.minimum(4 * np.array(h), H)
    if arm == "auto":
        return H
    raise ValueError(arm)


def setup(e, arm):
    p = Planner(e, FINE if arm == "fine" else CFG)
    bd = p.boundary
    assert not bd._states and not bd._points and not bd._local
    H = np.array([v["width"] for v in bd.precision])
    h = bd.frame.h
    assert np.all(h <= H)
    bd.frame = FineFrame(width(arm, h, H), bd.frame.origin)
    return p, dict(h=h, H=H, used=bd.frame.h, origin=bd.frame.origin)


def decide(e, p, rng, center, allowance):
    cpu = process_time()
    start = perf_counter()
    prev = None
    a = d = reason = None
    fired = False

    def on_deadline(*args):
        # A NumPy ufunc may replace the asynchronous Deadline exception
        # while comparing structured rows. Keep independent evidence of expiry.
        nonlocal fired
        fired = True
        expired(*args)

    try:
        if allowance is not None:
            if allowance <= 0:
                raise Deadline
            prev = signal.signal(signal.SIGPROF, on_deadline)
            signal.setitimer(signal.ITIMER_PROF, allowance)
        try:
            if p is None:
                a, center = optimize(e, rng, center)
            else:
                d = p.plan()
                a = d.action
        finally:
            if prev is not None:
                signal.setitimer(signal.ITIMER_PROF, 0)
    except Deadline:
        reason = "cpu"
    except Exhausted:
        reason = "calls"
    except ValueError as exc:
        # SciPy may wrap an asynchronous interrupt during CSR construction.
        # Ordinary conversion errors must remain visible.
        if not (fired and isinstance(exc.__cause__, Deadline)):
            raise
        reason = "cpu"
    except TypeError as exc:
        if not (fired and "Cannot compare structured arrays" in str(exc)):
            raise
        reason = "cpu"
    finally:
        if prev is not None:
            signal.signal(signal.SIGPROF, prev)
    duration = process_time() - cpu
    if fired or (allowance is not None and duration > allowance):
        reason = "cpu"
    return a, d, center, reason, duration, perf_counter() - start


def run(c, arm, mode):
    e = Meter(c)
    results = []
    init = process_time()
    wall = perf_counter()
    if arm == "cem":
        p = None
        meta = {}
        rng = np.random.default_rng(c + 220000)
        center = np.zeros((12, 4))
    else:
        rng = center = None
        p, meta = setup(e, arm)
    start_cpu = process_time() - init
    start_wall = perf_counter() - wall
    from contextlib import nullcontext

    with TemporaryDirectory() as tmp:
        session = (
            training_session(p, Path(tmp) / "r.gz", source=snapshot(stream(c)))
            if p
            else nullcontext((None, None))
        )
        with session as (info, _):
            if p:
                assert info["loaded"] and not p.explore
                p.branch += 1
                old = _digest(p.C.checkpoint_weights())
                meta["source"] = info["before"]["state_sha256"]
            while e.steps < e.limit and not e.event(e.s):
                before = e.calls - e.steps if e.steps else 0
                e.ceiling = before + CAP
                extra = 0 if e.steps else start_cpu
                counters = p.metrics.copy() if p else None
                a, d, center, fail, cpu, wall = decide(
                    e, p, rng, center, LIMIT - extra if mode == "cpu" else None
                )
                r = dict(
                    cpu=cpu + extra,
                    wall=wall + (0 if e.steps else start_wall),
                    calls=e.calls - e.steps - before,
                    stop=fail,
                )
                assert 0 <= r["calls"] <= CAP
                results.append(r)
                if fail:
                    break
                if p:
                    r["metrics"] = {
                        k: p.metrics[k] - counters[k]
                        for k in (
                            "prior_calls",
                            "restored_puct_context_hits",
                            "complete_iterations",
                            "oracle_samples",
                            "chain_expanded_nodes",
                            "chain_cache_hits",
                            "coarse_frontier_added",
                            "interpolated_points_built",
                            "diffusions",
                        )
                    }
                    assert r["metrics"]["prior_calls"] == sum(len(w["path"]) for w in d.passes)
                    assert r["calls"] == r["metrics"]["oracle_samples"] + (
                        0 if e.steps else CFG.warmup + len(e.actions)
                    )
                    r["paths"] = [w["path"] for w in d.passes]
                    p.execute(d)
                else:
                    e.step(a)
                r.update(action=a, state=e.s.tolist(), reward=stage(e))
            if p:
                assert not p.C.updates and old == _digest(p.C.checkpoint_weights())
                assert (
                    sum(float(n.visits.sum()) for n in p.tree.values())
                    == info["before"]["visits"]
                )
    return dict(case=c, arm=arm, mode=mode, init=start_cpu, records=results, **meta)


def job(spec):
    folder, c, arm, mode = spec
    path = folder / f"{c}_{mode}_{arm}.json.gz"
    if path.exists():
        return
    z = run(c, arm, mode)
    _save(path, z)
    print(c, mode, arm, len(z["records"]), z["records"][-1]["stop"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=CASES)
    parser.add_argument(
        "--modes", nargs="+", choices=["calls", "cpu"], default=["calls", "cpu"]
    )
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [
        (args.folder, c, ARMS[(i + c) % len(ARMS)], m)
        for m in args.modes
        for c in args.cases
        for i in range(len(ARMS))
    ]
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs))

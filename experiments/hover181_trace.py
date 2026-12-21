"""只在独立首决策重放中记录非重叠阶段和逐次实际扩散。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time_ns
from unittest.mock import patch

from experiments.hover180_run import Exhausted, Meter, pack
from experiments.hover181 import ARMS, CASES, setup, snapshot, stream
from experiments.hover181_warm import preload
from namp import fine, frontier, planner, regression, search
from namp.diffusion import ForwardChain
from namp.training import _save, training_session

STAGES = (
    "grow",
    "direction",
    "coarse",
    "next",
    "request",
    "refine",
    "rebuild",
    "backup",
    "other",
)


def summarize_visits(visits):
    """坐标重复、相同选中转移和相同单点边展开输入三级判定。"""
    output = Counter()
    points = set()
    laws = set()
    products = set()
    chains = set()
    for phase, chain, g, mass, selected, dt in visits:
        chains.add(chain)
        output[phase + "_ns"] += dt
        geom = tuple(g.exp), tuple(g.offset)
        for i, w in mass.items():
            r = g.rows[i][selected[i]]
            point = geom, g.points[i]
            law = point, tuple(r.prob.items())
            # 只比较单点 _edges 的输入。完整链另受其余首达点和历史事件的影响。
            product = (
                law,
                i,
                w,
                tuple(g.resolve(i, k[0]) for k in r.prob),
                tuple(tuple(r.front.get(k, {}).items()) for k in r.prob),
                frozenset(r.anchors),
            )
            output["same_point"] += int(point in points)
            output["same_law"] += int(law in laws)
            output["same_product"] += int(product in products)
            points.add(point)
            laws.add(law)
            products.add(product)
            output[phase] += 1
            output["nodes"] += 1
            output["edges"] += len(r.prob)
    output["chains"] = len(chains)
    return dict(output)


def profile(p):
    state = {"phase": "other", "rebuild": False, "it": 0}
    timings = Counter()
    calls = Counter()
    visits = []
    built = []
    frozen = []
    initial = []
    prepare = p.memory.prepare
    advance = ForwardChain.advance

    def capture(pp, g, z, counts):
        frozen.append((g, z))
        return prepare(pp, g, z, counts)

    def tick(chain, g, selected, admit=None):
        mass = chain.mass
        t = process_time_ns()
        result = advance(chain, g, selected, admit)
        visits.append((state["phase"], chain, g, mass, selected, process_time_ns() - t))
        return result

    def collect(fn, kind):
        def wrap(*args, **kw):
            outer = state["phase"]
            if kind == "refine" and outer == "grow":
                return fn(*args, **kw)
            assert outer == "other", (outer, kind)
            if kind == "grow":
                state["it"] += 1
                state["rebuild"] = False
            phase = "rebuild" if kind == "coarse" and state["rebuild"] else kind
            state["phase"] = phase
            start = process_time_ns()
            paid = p.boundary.env.calls
            try:
                result = fn(*args, **kw)
            finally:
                dt = process_time_ns() - start
                state["phase"] = outer
                timings[phase] += dt
                calls[phase] += p.boundary.env.calls - paid
            if kind == "grow":
                initial.append(result[1].n)
            if kind == "request":
                state["rebuild"] = bool(result)
            if kind == "coarse":
                n = args[1].points
                direct = sum(bool(group) for group in result.groups)
                built.append(
                    dict(
                        it=state["it"],
                        phase=phase,
                        lower=len(n),
                        direct=direct,
                        inserted=result.n - direct,
                        points=result.n,
                        exp=result.exp,
                        ns=dt,
                    )
                )
            return result

        return wrap

    d = None
    with ExitStack() as patches:
        patches.enter_context(patch.object(p.memory, "prepare", capture))
        patches.enter_context(patch.object(ForwardChain, "advance", tick))
        for mod, method, stage in [
            (fine, "build", "grow"),
            (search, "choose_direction", "direction"),
            (planner, "abstract_model", "coarse"),
            (planner, "diffuse", "next"),
            (frontier, "find_additions", "request"),
            (fine, "model", "refine"),
            (regression, "coarse_to_fine", "backup"),
        ]:
            patches.enter_context(
                patch.object(mod, method, collect(getattr(mod, method), stage))
            )
        start = process_time_ns()
        try:
            d = p.plan()
        except Exhausted:
            pass
        elapsed = process_time_ns() - start
    timings["other"] = elapsed - sum(timings.values())
    assert timings["other"] >= 0
    levels = []
    pos = 0
    if d:
        for w in d.passes:
            end = pos + 1 + len(w["path"])
            levels.append([pack(g, z) for g, z in frozen[pos:end][::-1]])
            pos = end
        assert pos == len(frozen)
    return dict(
        paid=p.boundary.env.calls,
        action=d.action if d else None,
        initial=initial,
        work=summarize_visits(visits),
        timings=dict(timings),
        calls=dict(calls),
        built=built,
        levels=levels,
        hits=p.metrics["chain_cache_hits"],
        diffusions=p.metrics["diffusions"],
    )


def trace(c, arm):
    e = Meter(c)
    p, meta = setup(e, arm)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=snapshot(stream(c))) as (info, _),
    ):
        p.branch += 1
        assert not p.explore
        return dict(
            case=c, arm=arm, source=info["before"]["state_sha256"], **meta, **profile(p)
        )


def job(spec):
    folder, c, arm = spec
    path = folder / f"{c}_trace_{arm}.json.gz"
    if path.exists():
        return
    z = trace(c, arm)
    _save(path, z)
    print(c, arm, z["work"]["nodes"], z["paid"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=CASES)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(
                job, [(args.folder, c, a) for c in args.cases for a in ARMS[:-1]]
            )
        )

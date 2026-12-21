"""只在构造和扩散粗图时传递分层预算。每个工作进程独立运行。"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time
from unittest.mock import patch

from experiments.early177 import base
from experiments.horizon_audit import pack_graph
from namp import abstraction, frontier, planner, regression
from namp.graph import DEAD, FAIL, GOAL, PRUNED, REPEAT, UNKNOWN
from namp.training import _save

NEW = range(178101, 178133)
ARCHIVE = base.ARCHIVE.parent / "portability178"
LIMITS = dict(A=(4, 4, 4), B=(8, 8, 8), C=(8, 16, 32), D=(16, 32, 64), E=(4, 8, 64))
ARMS = tuple(a + str(h) for h in (12, 24, 48) for a in LIMITS)
STEP = 8


@contextmanager
def temporary(p, cfg):
    old = p.c
    p.c = cfg
    try:
        yield
    finally:
        p.c = old


@contextmanager
def allocation(arm):
    assert arm in ARMS
    budgets = LIMITS[arm[0]]
    caps = [replace(base.CFG, interp_budget=x) for x in budgets]
    longer = replace(base.CFG, depth=int(arm[1:]))
    build = planner.abstract_model
    spread = planner.diffuse
    index = 0

    def abstract(p, lower, exp):
        nonlocal index
        index = 0 if not any(lower.exp) else index + 1
        assert p.c is base.CFG and index < 3
        with temporary(p, caps[index]):
            g = build(p, lower, exp)
        g.audit_level = index + 1
        assert sum(not v for v in g.groups) <= budgets[index]
        return g

    def diffuse(p, g):
        if g.source_exp is None:
            assert p.c is base.CFG
            return spread(p, g)
        with temporary(p, longer):
            return spread(p, g)

    with ExitStack() as stack:
        stack.enter_context(patch.object(planner, "abstract_model", abstract))
        for module in (planner, abstraction, frontier, regression):
            stack.enter_context(patch.object(module, "diffuse", diffuse))
        yield


def layer(g, chain):
    events = chain["events"]
    outside = sum(w for lab, w in events.items() if lab[0] == "unknown")
    tail = 1 - sum(events.values())
    assert tail >= -1e-9
    return dict(
        level=getattr(g, "audit_level", 0),
        nodes=g.n,
        added=sum(not v for v in g.groups),
        visited=sum(map(len, chain["paths"])),
        depth=len(chain["paths"]),
        outside=outside,
        unknown=events.get(UNKNOWN, 0),
        tail=max(0.0, tail),
        fail=events.get(FAIL, 0),
        goal=events.get(GOAL, 0),
        dead=events.get(DEAD, 0),
        repeat=events.get(REPEAT, 0),
        prune=events.get(PRUNED, 0),
    )


def observe(p, plan, detail):
    """同步保存实际回传的链。正向来源用于物理重放，逆向行不参与时域判定。"""
    levels = []
    graphs = []
    prepare = base.TailMemory.prepare

    def wrapped(m, pp, g, z, counts):
        if pp is p:
            k = layer(g, z)
            assert k["level"] == 3 - len(levels) % 4
            levels.append(k)
            if detail:
                record = pack_graph(g, z, z["selected"])
                for row in record["rows"]:
                    row[3] = None
                graphs.append(record)
        return prepare(m, pp, g, z, counts)

    before = p.metrics.copy()
    cpu = process_time()
    start = perf_counter()
    with patch.object(base.TailMemory, "prepare", wrapped):
        d = plan(p)
    wall = perf_counter() - start
    cpu = process_time() - cpu
    assert len(levels) == 4 * len(d.passes) and 3 <= len(d.passes) <= 7
    assert all(w["search"] and w["priors"] == 3 for w in d.passes)

    def ordered(seq):
        return [seq[i : i + 4][::-1] for i in range(0, len(seq), 4)]

    rows = base.features(p, d)
    j = next(i for i, r in enumerate(rows) if r["action"] == d.action)
    assert not d.verification["calls"]
    report = dict(
        j=j,
        rows=[
            {k: r[k] for k in ("cmd", "q", "A", "u", "fail", "closed", "depth")} for r in rows
        ],
        missing=d.passes[-1]["missing"],
        layers=ordered(levels),
        graphs=ordered(graphs),
        cpu=cpu,
        wall=wall,
        **{
            k: p.metrics[k] - before[k]
            for k in (
                "chain_expanded_nodes",
                "interpolated_points_built",
                "soft_transfers",
                "gain_sum",
            )
        },
    )
    return d, report


def run(g, c, arm):
    original = planner.Planner.plan
    results = []

    def plan(p):
        d, record = observe(p, original, p.boundary.env.steps + 1 == STEP)
        results.append(record)
        return d

    def decision(p, d, a, cost):
        return d, results.pop()

    with (
        allocation(arm),
        patch.object(planner.Planner, "plan", plan),
        patch.object(base, "decide", decision),
    ):
        data = base.run(g, c, "A")
    assert not results
    data.update(arm=arm, rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    return data


def job(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    start = perf_counter()
    r = run(g, c, a)
    _save(path, r)
    print(g, c, a, len(r["steps"]), r["calls"], round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(
                job, [(args.folder, g, c, a) for c in NEW for g in "ab" for a in args.arms]
            )
        )

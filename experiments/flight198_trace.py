"""Reconstruct selected coarse paths without using future states or wind."""

import argparse
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.hover180_paths import command
from benchmarks.hover196_paths import donor
from experiments.flight197 import TEST as HISTORY
from experiments.flight197_run import flags, measure
from experiments.flight198 import ARMS, PARENT, ROOT, TEST, read
from experiments.flight198_run import DIRECTIONS, forced, planner
from experiments.hover181_warm import preload
from experiments.hover196_trace import Provenance
from namp import abstraction
from namp.feedback import fork
from namp.graph import GOAL
from namp.training import _save


def extract(levels):
    """Build the modal prefix and highest-product path among earliest goal arrivals."""
    g = levels[-1]
    root = tuple(g["points"][g["root"]])
    best = {root: (1.0, [])}
    greedy = []
    current = root
    goals = []
    for (i, t, edges), parts in zip(g["rows"], g["parts"], strict=True):
        x = tuple(g["points"][i])
        if x not in best or len(best[x][1]) + 1 != t:
            continue
        prob, path = best[x]
        mode = max(range(len(edges)), key=lambda j: edges[j][2])
        for j, (y, status, mass) in enumerate(edges):
            if parts:
                action = levels[0]["src"][donor(parts, j)]
            else:
                _, action = command(levels, i)
            assert action is not None
            edge = [y, status, mass, action, bool(parts)]
            live = y is not None and status == 0
            if x == current and j == mode and len(greedy) + 1 == t:
                greedy.append(edge)
                current = tuple(y) if live else None
            if status == 1:
                goals.append((prob * mass, path + [edge]))
            if live:
                y = tuple(y)
                old = best.get(y)
                if old is None or len(old[1]) == t and old[0] < prob * mass:
                    best[y] = (prob * mass, path + [edge])
    assert bool(goals) == (g["positive"] > 0 and g["root_code"] == 0)
    goal = min(goals, key=lambda z: (len(z[1]), -z[0])) if goals else None
    return dict(
        exp=[list(v["exp"]) for v in levels],
        root=root,
        root_code=g["root_code"],
        modal=greedy,
        goal=goal,
        positive=g["positive"],
    )


def capture(p, arm, *, all_passes=False):
    audit = Provenance()
    result = []

    def record(levels, g, phase):
        if phase != "begin" or g is not levels[-1] or (result and not all_passes):
            return
        cache = {graph: z for (graph, _), z in p.chain_cache.items()}
        built = []
        for graph in levels[:2] if arm in DIRECTIONS else levels:
            z = cache[graph]
            raw = audit.pack(graph, z)
            raw["positive"] = z["events"].get(GOAL, 0.0)
            raw["root_code"] = graph.regions.anchor(graph.points[graph.root]) or 0
            for _, _, edges in raw["rows"]:
                for edge in edges:
                    if (
                        edge[0] is not None
                        and edge[1] == 0
                        and graph.regions.anchor(edge[0]) == 1
                    ):
                        edge[1] = 1
            built.append(raw)
        result.append([extract(built[: n + 1]) for n in range(len(built))])

    p.observe_backup = record
    try:
        with (
            patch.object(abstraction, "_interpolate", audit.borrow),
            forced(arm) if arm in DIRECTIONS else nullcontext(),
        ):
            d, r = measure(p, "post")
    finally:
        del p.observe_backup
    assert result
    return d, r, result


def initial(spec):
    folder, root, c, k = spec
    path = folder / f"{c}_{k}_paths.json.gz"
    if path.exists():
        return
    base = planner(root, c, k, "parent")
    rows = {}
    for arm in ("parent", *DIRECTIONS):
        p = fork(base)
        d, r, parts = capture(p, arm)
        if arm in DIRECTIONS:
            assert parts[0][0] == rows["parent"]["paths"][0]
        rows[arm] = dict(paths=parts[0], action=d.action, q=r["q"], cost=[r["calls"], r["cpu"]])
    _save(path, rows)
    print("path", c, k, flush=True)


def probe(spec):
    folder, root, c, k, arm, log = spec
    path = folder / f"{c}_{k}_{arm}_goals.json.gz"
    if path.exists():
        return
    out = []
    found = [i for i, r in enumerate(log) if r["strict"]]
    if found:
        p = planner(root, c, k, arm)
        for t in range(max(found) + 1):
            if t not in found:
                d, r = measure(p, "post")
            else:
                d, r, parts = capture(p, arm, all_passes=True)
                assert flags(r)["strict"]
                choices = [
                    (j, level, v)
                    for j, row in enumerate(parts)
                    for level, v in enumerate(row)
                    if level and v["goal"]
                ]
                j, level, v = min(
                    choices, key=lambda a: (len(a[2]["goal"][1]), -a[2]["goal"][0])
                )
                out.append(
                    dict(step=t, iteration=j, level=level, path=v, cost=[r["calls"], r["cpu"]])
                )
            assert np.array_equal(d.action, log[t]["action"])
            p.execute(d)
    _save(path, out)
    if found:
        print("goal", c, k, arm, len(found), flush=True)


def probes(folder, root, history):
    for c in HISTORY if history else TEST:
        if history:
            old = read(PARENT / f"{c}.json.gz")["data"]
        for k in range(3):
            for arm in ("parent",) if history else ARMS:
                log = (
                    old[k]["flights"]["post"]["records"]
                    if history
                    else read(folder / f"{c}_{k}_{arm}.json.gz")["log"]
                )
                if any(r["strict"] for r in log):
                    yield folder, root, c, k, arm, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--mode", choices=("paths", "history", "probes"), default="paths")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=12) as pool:
        if args.mode == "paths":
            list(
                pool.imap_unordered(
                    initial, [(args.folder, args.root, c, k) for c in TEST for k in range(3)]
                )
            )
        else:
            list(
                pool.imap_unordered(
                    probe, probes(args.folder, args.root, args.mode == "history")
                )
            )

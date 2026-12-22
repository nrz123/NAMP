"""Inspect the geometry of the original 108 contacts and all 13 root contacts after limiting."""

import argparse
import csv
import gc
from pathlib import Path

import numpy as np

from benchmarks.span213 import (
    DEST,
    ROOT,
    affected,
    load,
    make,
    preload,
    read,
    replay,
    save_table,
)
from namp.coordinates import nearest_vertex


def inspect(p, state, paths, contacts):
    grid = p.regions.grid
    assert not grid.periodic
    x = p.boundary.env.feat(np.asarray(state))
    local = p.boundary.frame.local(x)
    start = grid.fine(nearest_vertex(local), local)
    hits = outside = missed = 0
    for path, levels in zip(paths, contacts, strict=True):
        k = np.array([start])
        prev = np.zeros(len(start), dtype=int)
        for exp, detail in zip(path, levels[1:], strict=True):
            current = np.asarray(exp)
            factor = 1 << (current - prev)
            k = grid.project(k, (k + factor // 2) // factor, prev, current)
            prev = current
            if not (detail[0] > 0 and detail[1]):
                continue
            hits += 1
            view = p.regions.view(exp)

            def box(key):
                return grid.box(view.center(key), view.width)

            actual = box(tuple(k[0]))
            assert p.boundary.env.region_goal_box(actual.lo, actual.hi) == 1
            outside += not all(actual.lo[j] <= x[j] < actual.hi[j] for j in range(3))
            key = list(nearest_vertex(local / (1 << current)))
            for i, (lo, hi) in grid.ranges(exp).items():
                key[i] = min(hi, max(lo, key[i]))
            direct = box(tuple(key))
            assert all(direct.lo[j] <= x[j] < direct.hi[j] for j in range(3))
            missed += p.boundary.env.region_goal_box(direct.lo, direct.hi) != 1
    assert hits > 0
    return dict(hits=hits, outside=outside, missed=missed)


def run(group, folder=DEST):
    assert group in ("a", "b")
    preload()
    gc.disable()
    targets = {}
    for prefix, mode in (("", "limited"), ("nonroot_", "new")):
        with (folder / f"{prefix}{group}.csv").open() as f:
            for r in csv.DictReader(f):
                if r["outcome"] == "root_only":
                    targets[int(r["seed"]), r["task"], int(r["step"])] = mode
    base, info = load(ROOT / "scalar" / group, "scalar")
    gc.collect()
    gc.freeze()
    rows = []
    for ep in read(ROOT / "records" / f"trials_{group}_scalar.json.gz"):
        seed, task = ep["seed"], ep["task"]
        stages = [i for i, s in enumerate(ep["log"]) if affected(s, False)]
        checks = [i for i in range(len(ep["log"])) if (seed, task, i) in targets]
        if not stages and not checks:
            continue
        gc.collect()
        p = make(seed, task, "scalar")

        def collect(q, i, obs, data):
            if (seed, task, i) in targets:
                assert data["outcome"] == "root_only"
                state = q.boundary.env.s
                hits = inspect(q, state, obs["paths"], obs["contacts"])
                rows.append(
                    dict(
                        mode=targets[seed, task, i],
                        group=group,
                        seed=seed,
                        task=task,
                        step=i,
                        **hits,
                    )
                )

        for i in stages:
            s = ep["log"][i]
            state = ep["log"][i - 1]["state"] if i else p.boundary.env.s
            hits = inspect(p, state, s["paths"], s["contacts"])
            rows.append(
                dict(mode="original", group=group, seed=seed, task=task, step=i, **hits)
            )
        for nonroot in (False, True):
            seen = [i for i in checks if affected(ep["log"][i], nonroot)]
            if seen:
                replay(
                    dict(ep, log=ep["log"][: 1 + max(seen)]),
                    base,
                    info,
                    nonroot,
                    inspect=collect,
                )
                print(seed, task, seen, flush=True)
    assert sum(r["mode"] != "original" for r in rows) == len(targets)
    save_table(folder / f"geometry_{group}.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=("a", "b"))
    ap.add_argument("--out", type=Path, default=DEST)
    args = ap.parse_args()
    run(args.group, args.out)

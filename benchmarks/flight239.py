"""Interleaved full planners and an independent rolling reference on unseen starts."""

import argparse
import csv
import gc
import hashlib
import sys
from itertools import permutations
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA
from benchmarks.flight236 import COLUMNS as PRIOR
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS
from benchmarks.flight237_reference import control
from benchmarks.flight238 import courses, text
from benchmarks.flight238_holdout import Exact
from experiments.flight239 import make
from experiments.hover181_warm import preload

ARMS = ("R238", "geometry", "value", "pool")
ORDERS = tuple(permutations(ARMS))
SEEDS = range(253101, 253117)
STRESS = range(254101, 254117)
COLUMNS = [*PRIOR, "policy", "digest", "routes"]


def cases(shard):
    for i, (scene, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if scene.startswith("gust") else SEEDS
        for seed in seeds[shard::4]:
            for j, task in enumerate(TASKS):
                yield i, scene, cls, seed, j, task


def trace(log):
    if not log:
        return "", ""
    roots, boxes, values, prefixes = log["pool"]
    pool = text((roots, [(b.lo, b.hi) for b in boxes], values, prefixes))
    digest = hashlib.sha256(pool.encode()).hexdigest()
    data = {k: v for k, v in log.items() if k not in ("pool", "selected")}
    selected = []
    for i, k, q, hit, box, path in log["selected"]:
        joint = [j for j, x in enumerate(path, 1) if box.contains(x)]
        spatial = [
            j
            for j, x in enumerate(path, 1)
            if all(box.lo[a] <= x[a] < box.hi[a] for a in range(3))
        ]
        selected.append(
            [i, k, q, int(hit), len(path), min(joint, default=0), min(spatial, default=0)]
        )
    return digest, text(dict(data, selected=selected))


def flight(base, scene, cls, seed, task, arm):
    if arm == "pool":
        yield from control(scene, cls, seed, task, arm)
        return
    env = cls(seed, task)
    p = make(seed, env, arm, Exact)
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
        if not row["cut"]:
            row["action"] = " ".join(str(float(u)) for u in p.executed)
            row["policy"] = text(p.feedback.tolist()) if p.feedback else ""
            row["digest"], row["routes"] = trace(p.route_log)
        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
        yield dict(scene=scene, **row)


def run(root, shard):
    preload()
    base = restore(root, 226101 + shard % 2)
    gc.collect()
    for i, scene, cls, seed, j, task in cases(shard):
        for arm in ORDERS[(i * 7 + seed - SEEDS.start + j * 11) % len(ORDERS)]:
            yield from flight(base, scene, cls, seed, task, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--shard", type=int, choices=range(4), required=True)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.shard):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

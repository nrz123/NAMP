"""Interleaved NAMP variants on matched starts with common exogenous wind."""

import argparse
import csv
import gc
import hashlib
from multiprocessing import get_context
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS
from benchmarks.flight238 import courses, text
from benchmarks.flight238_holdout import Exact
from benchmarks.flight239 import COLUMNS as PRIOR
from benchmarks.flight239 import flight as previous
from experiments.flight240 import MODES, make
from experiments.hover181_warm import preload

ARMS = (*MODES, "R239", "pool")
SEEDS = range(255101, 255117)
STRESS = range(256101, 256117)
COLUMNS = [*PRIOR, "audit"]


def cases(shard):
    for i, (name, cls) in enumerate(courses()):
        seeds = (*SEEDS, *STRESS) if name.startswith("gust") else SEEDS
        for seed in seeds[shard::8]:
            for j, task in enumerate(TASKS):
                k = (i * 3 + j + seed - SEEDS.start) % len(ARMS)
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def trace(log):
    digest = ""
    data = {k: v for k, v in log.items() if k not in ("routes", "pool")}
    if "pool" in log:
        digest = hashlib.sha256(text(log["pool"]).encode()).hexdigest()
        data["routes"] = []
        for i, hit, box, path, u in log["routes"]:
            joint = next((j for j, x in enumerate(path, 1) if box.contains(x)), 0)
            spatial = next(
                (
                    j
                    for j, x in enumerate(path, 1)
                    if all(box.lo[k] <= x[k] < box.hi[k] for k in range(3))
                ),
                0,
            )
            data["routes"].append([i, int(hit), len(path), joint, spatial, u])
    return digest, text(data) if data else ""


def flight(base, scene, cls, seed, task, arm, *, factory=make, encode=trace):
    if arm in ("pool", "R239"):
        for r in previous(base, scene, cls, seed, task, "value" if arm == "R239" else arm):
            r["arm"] = arm
            yield r
        return
    env = cls(seed, task)
    p = factory(seed, env, arm, Exact)
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
        if not row["cut"]:
            row["action"] = " ".join(str(float(u)) for u in p.executed)
            row["policy"] = text(p.feedback.tolist()) if p.feedback else ""
            row["digest"], row["audit"] = encode(p.audit)
        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
        yield dict(scene=scene, **row)


def run(base, folder, shard, *, design=cases, rollout=flight):
    with (folder / f"{shard}.csv").open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        for scene, cls, seed, task, order in design(shard):
            for arm in order:
                for row in rollout(base, scene, cls, seed, task, arm):
                    out.writerow(row)
                fp.flush()


def main(root, folder, parity, shard, *, runner=run):
    preload()
    folder.mkdir(parents=True, exist_ok=True)
    base = restore(root, 226101 + parity)
    gc.collect()
    # Read-only checkpoint pages stay shared. All writable nodes are private per episode.
    gc.freeze()
    if shard is not None:
        runner(base, folder, shard)
        return
    ctx = get_context("fork")
    workers = [ctx.Process(target=runner, args=(base, folder, s)) for s in range(parity, 8, 2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(w.exitcode for w in workers):
        raise RuntimeError("shard failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--parity", type=int, choices=(0, 1))
    group.add_argument("--shard", type=int, choices=range(8))
    args = ap.parse_args()
    main(
        args.root,
        args.output,
        args.parity if args.shard is None else args.shard % 2,
        args.shard,
    )

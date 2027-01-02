"""Fresh strong-wind confirmation after repairing promoted first actions."""

import argparse
import gc
from multiprocessing import get_context
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight237 import TASKS
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import run
from benchmarks.flight246_summary import starts
from benchmarks.flight247 import COLUMNS, designs, flight
from benchmarks.flight247 import cases as initial
from benchmarks.flight247_summary import audit_set
from experiments.hover181_warm import preload

ARMS = ("R246", "R247", "CEM8")
SEEDS = range(272101, 272133)
REFS = ("R246", "CEM8")


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        if not name.startswith("gust"):
            continue
        for seed in SEEDS[shard::8]:
            for j, task in enumerate(TASKS):
                k = (seed + i + j) % 3
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, seed, task, order if (seed // 8) % 2 else order[::-1]


def worker(base, folder, shard):
    for i in (shard, shard + 4):
        run(base, folder, i, design=cases, rollout=flight)


def measure(root, folder):
    preload()
    folder.mkdir(exist_ok=True, parents=True)
    models = [restore(root, 226101 + i) for i in range(2)]
    gc.collect()
    gc.freeze()
    children = []
    for i in range(4):
        child = get_context("fork").Process(target=worker, args=(models[i % 2], folder, i))
        child.start()
        children.append(child)
    for child in children:
        child.join()
    if any(p.exitcode for p in children):
        raise RuntimeError("confirmation shard failed")


def audit(folder, out, root, check):
    now = starts(cases)
    assert len(now) == 64 and now.isdisjoint(starts(initial))
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    assert len(keys) == len(set(keys)) == 128
    audit_set(
        trials(folder.glob("*.csv"), COLUMNS),
        out,
        check or out / "recheck",
        root,
        keys,
        ARMS,
        REFS,
        (("confirmation", SEEDS),),
        SEEDS,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--root", type=Path)
    mode.add_argument("--recheck", type=Path)
    args = ap.parse_args()
    if args.root:
        measure(args.root, args.folder)
    audit(args.folder, args.output, args.root, args.recheck)

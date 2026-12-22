"""Freeze inherited and updated policies, rotate all arms within each matched task."""

import argparse
import gc
from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import flight201_run as run201
from experiments.flight202 import ALL, MODES, PRE, ROOT, TEST, TRAIN, source, stopping
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload

# Limit resident snapshots to one parent and five learned checkpoints.
frozen = lru_cache(maxsize=6)(run201.frozen.__wrapped__)


@contextmanager
def protocol():
    with patch.multiple(
        run201, PRE=PRE, TEST=TEST, source=source, stopping=stopping, frozen=frozen
    ):
        yield run201


def check_complete(root):
    for m in MODES:
        for g, seeds in TRAIN.items():
            folder = root / m / g
            records = read(folder / "training.json.gz")
            if [r["seed"] for r in records["episodes"]] != list(seeds):
                raise ValueError(f"unfinished training: {m}/{g}")


def run(folder, root, workers):
    folder.mkdir(parents=True, exist_ok=True)
    check_complete(root)
    preload()
    with protocol() as runner:
        for g in TRAIN:
            seeds = [c for c in TEST if stream(c) == g]
            jobs = [
                (folder, root, c, k, m)
                for c in seeds
                for k in range(3)
                for m in np.roll(ALL, (c + k) % len(ALL)).tolist()
                if not (folder / f"{c}_{k}_{m}.json.gz").exists()
            ]
            if not jobs:
                continue
            frozen.cache_clear()
            gc.collect()
            for arm in ALL:
                frozen(runner.bank(root, seeds[0], arm))
            # Avoid dirtying shared read-only objects in each fork's cycle collector.
            gc.collect()
            gc.freeze()
            try:
                with get_context("fork").Pool(workers) as pool:
                    list(pool.imap_unordered(runner.job, jobs))
            finally:
                gc.unfreeze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.folder, args.root, args.workers)

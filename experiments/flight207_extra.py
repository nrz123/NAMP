"""Complete action audits at all coarse-only contacts and all delayed first hits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.flight207 import ROOT, TEST
from experiments.flight207_menu import check, sample
from experiments.flight207_run import MODES, prepare
from experiments.hover180 import read
from scenarios.flight203 import TASKS


def population(labels):
    """Miss at step 0 is required for a delayed first hit. Outcomes never enter."""
    cases = []
    for (c, t), seq in sorted(labels.items()):
        for i, k in enumerate(seq):
            if k == "coarse" or (k == "hit" and i and "hit" not in seq[:i]):
                cases.append((c, t, i, k))
    return cases


def remaining(labels):
    covered = set(sample(labels))
    return [k for k in population(labels) if k not in covered]


def run(folder, root, workers):
    labels = {
        (c, t): [r["group"] for r in read(folder / f"{c}_{t}_pairs.json.gz")]
        for c in TEST
        for t in TASKS
    }
    todo = remaining(labels)
    print("additional", len(todo), "of", len(population(labels)), flush=True)
    prepare(root, MODES)
    todo.sort(key=lambda x: x[2])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(check, [(folder, root, *r) for r in todo]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(a.folder, a.root, a.workers)

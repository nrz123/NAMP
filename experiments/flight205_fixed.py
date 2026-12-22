"""Hold the first projection fixed. Retest R204 examples separately from new starts."""

import argparse
import csv
import gc
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight204, flight204_fixed
from experiments import flight205_run as live
from experiments.flight205 import ROOT, TEST, TRAIN
from experiments.hover181_warm import preload
from namp.training import _save
from scenarios.flight203 import TASKS

FIXED = ("base", "root", "guard", "root_mask", "guard_mask")
HISTORY = FIXED[1:]


def examples():
    with (flight204.ROOT / "patterns.csv").open(encoding="utf-8") as file:
        return {(int(row["seed"]), row["task"]): row for row in csv.DictReader(file)}


def trial(item):
    folder, root, c, task, old = item
    path = folder / f"{c}_{task}_fixed.json.gz"
    if path.exists():
        return
    gc.set_threshold(30000, 200, 200)
    arms = HISTORY if old else FIXED
    # Match the R203 parent used in R204's own controlled first expansion.
    with (
        patch.object(live, "frozen", live.prior.frozen) if old else nullcontext(),
        patch.multiple(flight204_fixed, planner=live.planner, capture=live.capture),
    ):
        rows = {a: flight204_fixed.controlled(root, c, task, a) for a in arms}
    for r in rows.values():
        assert r["levels"][0] == rows["root"]["levels"][0]
    _save(path, rows)
    print(c, task, flush=True)


def run(folder, root, workers, old):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    loader = live.prior.frozen if old else live.frozen
    for g in TRAIN:
        loader(root, g, True)
    cases = list(examples()) if old else [(c, t) for c in TEST for t in TASKS]
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(trial, [(folder, root, c, t, old) for c, t in cases]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--history", action="store_true")
    a = ap.parse_args()
    run(a.folder, a.root, a.workers, a.history)

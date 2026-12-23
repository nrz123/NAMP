"""R214 frozen evaluation. A task owns one restored tree and never updates it."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.flight214 import (
    ARMS,
    BANKS,
    GROUPS,
    ROOT,
    TEST,
    Frozen,
    load,
    make,
    study,
)
from experiments.flight_evaluation import Geometry as Geometry
from experiments.flight_evaluation import evaluate_flight
from experiments.flight_evaluation import trace as trace
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _save
from scenarios.flight203 import TASKS


def flight(seed, task, arm):
    p = make(seed, task, arm, Frozen)
    return evaluate_flight(p, seed, task, arm, study, geometry=True, actions=True)


def trial(job):
    root, arm, seed, task = job
    folder = root / "trials" / arm
    dest = folder / f"{seed}_{task}.json.gz"
    if dest.exists():
        assert read(dest)["checkpoint"] == BANKS[arm][1]["state_sha256"]
        return True
    gc.collect()
    try:
        data = flight(seed, task, arm)
    except RuntimeError as err:
        info = err.args[0]
        if not (isinstance(info, tuple) and len(info) == 4 and info[-1] == "cpu"):
            raise
        with dest.with_suffix("").with_suffix(".cutoff").open("a") as f:
            print(info[1], file=f)
        print("cutoff", arm, seed, task, info[1], flush=True)
        return False
    _save(dest, data)
    print("trial", arm, seed, task, data["event"], len(data["log"]), flush=True)
    return True


def run(root, arm, group, workers):
    # Shared parent tree, private nodes/weights for each episode. No test feedback.
    preload()
    gc.disable()
    folder = root / "trials" / arm
    folder.mkdir(parents=True, exist_ok=True)
    BANKS[arm] = load(root / arm / group, arm)
    gc.collect()
    gc.freeze()
    jobs = [(root, arm, c, t) for c in TEST if stream(c) == group for t in TASKS]
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            done = list(pool.map(trial, jobs))
            missing = [job for job, ok in zip(jobs, done, strict=True) if not ok]
            print("initial", arm, group, sum(done), len(jobs), flush=True)
            if missing:
                # Replay whole interrupted episodes at the exact same limits.
                retried = list(pool.map(trial, missing))
                missing = [job for job, ok in zip(missing, retried, strict=True) if not ok]
        for job in missing:
            trial(job)
        total = sum((folder / f"{c}_{t}.json.gz").exists() for _, _, c, t in jobs)
        print("complete", arm, group, total, len(jobs), flush=True)
    finally:
        gc.unfreeze()
        BANKS.clear()
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("positive workers required")
    for group in args.groups:
        for arm in args.arms:
            run(args.folder, arm, group, args.workers)

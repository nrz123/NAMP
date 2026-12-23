"""One common-state ranking probe per case, then independent closed-loop test flights."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.flight211 import (
    ARMS,
    BANKS,
    GROUPS,
    SOURCE,
    TEST,
    load,
    make,
    study,
)
from experiments.flight_evaluation import evaluate_flight
from experiments.flight_evaluation import trace as trace
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import RegionPlanner
from namp.training import _digest, _save
from scenarios.flight203 import TASKS


def flight(seed, task, arm, phase):
    p = make(seed, task, arm, RegionPlanner)
    return evaluate_flight(p, seed, task, arm, study, probe=phase == "probe", signed=False)


def case(job):
    folder, seed, task, arms = job
    shift = ((seed - TEST.start) // 2 + list(TASKS).index(task)) % len(arms)
    order = arms[shift:] + arms[:shift]
    gc.collect()
    results = {}
    for arm in order:
        path = folder / arm / f"{seed}_{task}.json.gz"
        if path.exists():
            row = read(path)
            assert row["checkpoint"] == BANKS[arm][1]["state_sha256"]
        else:
            try:
                row = flight(seed, task, arm, folder.name)
            except RuntimeError as error:
                # Keep the hard planning timer. Finish other cases even if a
                # worker reaches its CPU ceiling. No partial state is reused.
                data = error.args[0] if error.args else None
                if not (isinstance(data, tuple) and len(data) == 4 and data[3] == "cpu"):
                    raise
                print("CPU cutoff", seed, task, arm, data[1], flush=True)
                return (seed, task, arm, data[1])
            _save(path, row)
        results[arm] = row
    assert len({r["env"] for r in results.values()}) == 1
    if folder.name == "probe":
        assert len({_digest(r["log"][0]["pre"]) for r in results.values()}) == 1
    print(folder.name, seed, task, *(results[a]["event"] for a in arms), flush=True)


def run(root, phase, arms, groups, workers):
    folder = root / phase
    for arm in arms:
        (folder / arm).mkdir(exist_ok=True, parents=True)
    preload()
    gc.set_threshold(30000, 200, 200)
    for group in groups:
        if phase == "probe":
            base = load(SOURCE / group, "control")
            for arm in arms:
                BANKS[arm] = base
            del base
        else:
            for arm in arms:
                BANKS[arm] = load(root / arm / group, arm)
                gc.collect()
        print("loaded", phase, group, *arms, flush=True)
        gc.collect()
        gc.freeze()
        try:
            gc.set_threshold(30000, 200, 200)
            jobs = [(folder, c, t, arms) for c in TEST if stream(c) == group for t in TASKS]
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("fork")
            ) as pool:
                cutoffs = [r for r in pool.map(case, jobs) if r is not None]
            if cutoffs:
                _save(folder / f"cutoffs_{group}.json.gz", cutoffs)
                # Retest the complete affected flight in isolation with exactly
                # the same planning cap. A second cutoff is a hard failure.
                for seed, task, _, _ in cutoffs:
                    if case((folder, seed, task, arms)) is not None:
                        raise RuntimeError(("repeated CPU cutoff", seed, task))
        finally:
            gc.unfreeze()
            BANKS.clear()
            gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    run(
        a.folder,
        "probe" if a.probe else "trials",
        tuple(dict.fromkeys(a.arms)),
        a.groups,
        a.workers,
    )

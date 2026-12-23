"""R215 paired closed-loop flights before and after independent continuations."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from experiments.flight209 import GROUPS
from experiments.flight215 import ARMS, ROOT, SOURCE, TEST, make, study
from experiments.flight_evaluation import evaluate_flight
from experiments.flight_training import Frozen
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.graph import event_of
from namp.training import _save
from scenarios.flight203 import TASKS

PHASES = ("frozen", "continued")


def enters_stopped(g, row):
    """Ordinary successor with no moving action, excluding anchors and stopped actions."""
    for label, weight in row.coefficient.items():
        if event_of(label) is not None or not weight:
            continue
        kind, dst = g.resolve(g.root, label)
        if kind == "known" and g.dead(dst) and g.regions.anchor(g.points[dst]) is None:
            return True
    return False


class Audit(Frozen):
    """Inspect only the final pass. No dynamics queries or changes to the chosen control."""

    def _choose_action(self, graph, step, passes, credits):
        decision = super()._choose_action(graph, step, passes, credits)
        actions = [*self.actions, decision.action]
        blocked = [
            i
            for i, a in enumerate(actions)
            if enters_stopped(graph, self.row_cache[self.plan_root, a])
        ]
        if self.stopped_value == -1:
            for i in blocked:
                assert abs(self.root_parts[i][1] - self.layer_decay) < 1e-10
        # The same graph may have more than one cached selection.
        coarse = {g for g, _ in self.chain_cache if g.source_exp is not None}
        coarse_blocked = sum(
            any(enters_stopped(g, row) for row in g.rows[g.root]) for g in coarse
        )
        self.stops.append(dict(blocked=blocked, coarse_blocked=coarse_blocked))
        return decision


def flight(seed, task, arm):
    p = make(seed, task, arm, Audit)
    p.audit_channels = True
    p.stops = []
    data = evaluate_flight(p, seed, task, arm, study, geometry=True, actions=True)
    for row, diagnostic in zip(data["log"], p.stops, strict=True):
        row.update(diagnostic)
    return data


def trial(job):
    folder, seed, task, arm = job
    dest = folder / arm / f"{seed}_{task}.json.gz"
    if dest.exists():
        assert read(dest)["checkpoint"] == study.banks[arm][1]["state_sha256"]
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


def run(root, phase, group, workers):
    folder = root / phase / "trials"
    for arm in ARMS:
        (folder / arm).mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in TEST:
        if stream(c) != group:
            continue
        for i, task in enumerate(TASKS):
            order = ARMS if (c // 2 + i) % 2 else ARMS[::-1]
            jobs.extend((folder, c, task, a) for a in order)
    gc.disable()
    try:
        if phase == "frozen":
            common = study.previous_load(SOURCE / group, "r214")
            study.banks.update(dict.fromkeys(ARMS, common))
        else:
            for arm in ARMS:
                study.banks[arm] = study.load(root / arm / group, arm)
        print("loaded", phase, group, len(jobs), flush=True)
        gc.collect()
        gc.freeze()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
            remaining = jobs
            for _ in range(2):
                done = list(pool.map(trial, remaining))
                remaining = [j for j, ok in zip(remaining, done, strict=True) if not ok]
                if not remaining:
                    break
        # Always restart the whole interrupted episode at the original hard limits.
        failed = [j for j in remaining if not trial(j)]
        print("complete", phase, group, len(jobs) - len(failed), len(jobs), flush=True)
        if failed:
            raise RuntimeError(("repeated CPU cutoff", failed))
    finally:
        gc.unfreeze()
        study.banks.clear()
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--phase", choices=PHASES, required=True)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    preload()
    for group in args.groups:
        run(args.folder, args.phase, group, args.workers)

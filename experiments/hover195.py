"""Per-scale depth scheduling for R195. The R194 planner is unchanged."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.hover180 import Hover
from experiments.hover181_warm import preload
from experiments.hover194 import CASES as HISTORY
from experiments.hover194 import config, run
from experiments.hover194_returns import job as label_job
from namp import fine, regression
from namp.replay import ReusingModel
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability195"
NEW = tuple(range(195201, 195265))
CASES = (*HISTORY, *NEW)
TRACE = ("base", "cut8", "bridge8", "cut6", "bridge6")
ARMS = (*TRACE, "lateCut", "lateBridge")
DEPTH = {
    "base": (12, 12),
    "cut8": (8, 8),
    "bridge8": (8, 12),
    "cut6": (6, 6),
    "bridge6": (6, 12),
    "lateCut": (8, 8),
    "lateBridge": (8, 12),
}


def limits(arm, step):
    if arm.startswith("late") and Hover.limit - step > 8:
        return DEPTH["base"]
    return DEPTH[arm]


def trial(c, arm, audit=False):
    base = config("d12")
    settings = {k: replace(base, depth=k) for k in (6, 8, 12)}
    build, project, backup = fine.build, ReusingModel.project_chain, regression.coarse_to_fine
    logs = []

    def near(p, root):
        before = p.c
        p.c = settings[limits(arm, p.boundary.env.steps)[0]]
        try:
            return build(p, root)
        finally:
            p.c = before

    def far(graph, p, lower):
        before = p.c
        p.c = settings[limits(arm, p.boundary.env.steps)[1]]
        try:
            return project(graph, p, lower)
        finally:
            p.c = before

    def record(p, levels):
        # paths counts expanded sources, including transitions to terminal/outside cells.
        info = {g: z for (g, _), z in p.chain_cache.items()}
        logs.append((levels[0].points.copy(), [len(info[g]["paths"]) for g in levels]))
        return backup(p, levels)

    with (
        patch.object(fine, "build", near),
        patch.object(ReusingModel, "project_chain", far),
        patch.object(regression, "coarse_to_fine", record),
    ):
        z = run(c, "d12", audit=audit)
    z["variant"] = arm
    if not audit:
        it = iter(logs)
        for r in z["records"]:
            if r["stop"]:
                break
            rows = [next(it) for _ in r["paths"]]
            r["lengths"] = [v for _, v in rows]
            if arm == "base":
                r["coordinates"] = [coords for coords, _ in rows]
        if not z["records"][-1]["stop"]:
            assert next(it, None) is None
    return z


def jobs(folder, arms, cases):
    for i, c in enumerate(cases):
        j = (i // 2 + i % 2) % len(arms)
        for a in arms[j:] + arms[:j]:
            yield folder, c, a


def worker(job):
    folder, c, a, audit = job
    path = folder / f"{'trace_' if audit else ''}{c}_{a}.json.gz"
    if path.exists():
        return
    z = trial(c, a, audit)
    _save(path, z)
    print(c, a, z["stop"] if audit else z["records"][-1]["stop"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--mode", choices=["labels", "flights", "trace"], default="flights")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        if args.mode == "labels":
            todo = ((args.folder, c, j) for c in NEW for j in range(len(Hover.actions)))
            list(pool.imap_unordered(label_job, todo))
        else:
            audit = args.mode == "trace"
            todo = ((*x, audit) for x in jobs(args.folder, TRACE if audit else ARMS, CASES))
            list(pool.imap_unordered(worker, todo))

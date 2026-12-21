"""Frozen MuJoCo hover trials with direct fine dynamics and optional coarse inference."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover184 as runner
from experiments import hover184_trace, hover194
from experiments.hover180 import CFG, Hover
from experiments.hover181_warm import preload
from experiments.hover194_returns import job as label_job
from experiments.hover195 import CASES as HISTORY
from experiments.hover195 import jobs
from experiments.hover196_trace import Provenance
from namp import RegionPlanner, abstraction, fine, regression
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability196"
NEW = tuple(range(196201, 196265))
CASES = (*HISTORY, *NEW)
# fine depth, coarse depth, enable neighbor inference
ARMS = {
    "base": (12, 12, False),
    "off12": (12, 12, False),
    "on12": (12, 12, True),
    "off8": (8, 12, False),
    "on8": (8, 12, True),
    "off6": (6, 12, False),
    "on6": (6, 12, True),
    "long6": (6, 24, True),
}


def config(arm):
    _, q, enabled = ARMS[arm]
    return replace(CFG, depth=q, fit=False, interp_budget=CFG.interp_budget if enabled else 0)


def trial(c, arm, audit=False, reuse=True):
    cfg = config(arm)
    near = replace(cfg, depth=ARMS[arm][0])
    factory = partial(RegionPlanner, direct_interpolation=arm != "base")
    build, backup = fine.build, regression.coarse_to_fine
    logs = []
    trace = Provenance() if audit else None

    def build_near(p, root):
        assert p.c == cfg
        p.c = near
        try:
            return build(p, root)
        finally:
            p.c = cfg

    def record(p, levels):
        info = {g: z for (g, _), z in p.chain_cache.items()}
        logs.append(
            [(len(info[g]["paths"]), sum(not group for group in g.groups)) for g in levels]
        )
        return backup(p, levels)

    with (
        patch.object(fine, "build", build_near),
        patch.object(regression, "coarse_to_fine", record),
        patch.object(runner, "settings", lambda _: (cfg, factory)),
        patch.object(hover194, "config", lambda _: cfg),
        patch.object(hover184_trace, "regional_pack", trace.pack) if audit else nullcontext(),
        patch.object(abstraction, "_interpolate", trace.borrow) if audit else nullcontext(),
    ):
        z = hover194.run(c, "d12" if reuse else "clock", audit=audit)
    z.update(arm=arm, fine_depth=near.depth, matrix_coarse=arm != "base")
    if not audit:
        it = iter(logs)
        for r in z["records"]:
            if r["stop"]:
                break
            rows = [next(it) for _ in r["paths"]]
            r["lengths"] = [[k for k, _ in vals] for vals in rows]
            r["added"] = [[n for _, n in vals] for vals in rows]
        if not z["records"][-1]["stop"]:
            assert next(it, None) is None
    return z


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
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        if args.mode == "labels":
            todo = (
                (args.folder, c, j)
                for c in args.cases
                if c in NEW
                for j in range(len(Hover.actions))
            )
            list(pool.imap_unordered(label_job, todo))
        else:
            audit = args.mode == "trace"
            todo = ((*x, audit) for x in jobs(args.folder, tuple(ARMS), args.cases))
            list(pool.imap_unordered(worker, todo))

"""R184. Matched 2 x 3 regional planning trials with frozen attention and PUCT."""

import argparse
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover180 import CFG
from experiments.hover181_warm import preload
from experiments.hover182 import LIMITS, meter
from namp import RegionPlanner
from namp.training import _digest, _save

ROOT = Path(__file__).resolve().parents[1] / "portability184"
CASES = range(184101, 184165)
ARMS = tuple(f"{k}_{j}" for k in ("on", "off") for j in ("all", "root", "none"))
MODES = (*LIMITS, "audit")


class RootOnly(RegionPlanner):
    fit_root_only = True


def settings(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    interpolation, fit = arm.split("_")
    return replace(
        CFG, interp_budget=CFG.interp_budget if interpolation == "on" else 0, fit=fit != "none"
    ), RootOnly if fit == "root" else RegionPlanner


def describe(p, d):
    counters = {}
    if getattr(p, "action_blend", None) is not None:
        counters["final_blend"] = d.verification["blend"]
        counters["blend"] = {
            key: p.metrics["blend_" + key]
            for key in (
                "evaluations",
                "contributors",
                "failures",
                "candidates",
                "root_candidates",
            )
        }
    if getattr(p, "engine", None) == "direct":
        counters["direct"] = dict(
            rows=p.metrics["direct_rows"],
            banks=len(p.sample_banks),
            refinements=p.metrics["sample_refinements"],
        )
    if getattr(p, "engine", None) in ("mapped", "direct"):
        f = p.regions
        counters["mapping"] = {
            k: getattr(f, k) for k in ("bound", "batched", "batches", "rebound", "possible")
        }
    if getattr(p, "engine", None) in ("cached", "batch", "mapped", "direct"):
        counters["reuse"] = {
            k: p.metrics[k]
            for k in (
                "graph_patches",
                "buffer_grows",
                "buffer_reuses",
                "outside_reuses",
                "edge_reuses",
                "selection_reuses",
                "c_input_hits",
                "c_input_builds",
                "c_local_shared",
                "batch_queries",
                "batch_launches",
                "oracle_samples",
            )
        }
    return dict(
        **counters,
        decision=_digest([d.action, d.passes, d.candidates, d.verification]),
        fits=len(p.fit_cache),
        candidates=len(d.candidates),
        novel=int(d.action not in p.actions),
        revision=p.regions.revision,
    )


def run(c, arm, mode, *, engine="reference", control=None, reuse=False):
    config, planner = settings("off_none" if arm == "off_weighted" else arm)
    # Historical hover trials use the region semantics of their archived runs.
    factory = partial(planner, engine=engine, control=control, reuse=reuse, legacy_regions=True)
    with patch.object(trial, "Planner", factory), patch.object(trial, "CFG", config):
        if mode == "audit":
            from experiments.hover184_trace import trace

            return trace(c, arm)
        extra = []
        with patch.object(trial, "LIMIT", LIMITS[mode]), meter() as audit:
            decide = trial.decide

            def measured(e, p, *args):
                result = decide(e, p, *args)
                # The clock stops before serialization. No graph diagnostics in timed runs.
                extra.append({} if result[3] else describe(p, result[1]))
                return result

            with patch.object(trial, "decide", measured):
                data = trial.run(c, "auto", "cpu")
    data.update(arm=arm, mode=mode, limit=LIMITS[mode])
    for step, work, details in zip(data["records"], audit, extra, strict=True):
        step.update(details, work=work)
    return data


def job(spec):
    folder, c, arm, mode = spec
    path = folder / f"{c}_{mode}_{arm}.json.gz"
    if path.exists():
        return
    z = run(c, arm, mode)
    _save(path, z)
    if mode == "audit":
        print(c, mode, arm, z["calls"], z["stop"], flush=True)
    else:
        rs = z["records"]
        print(
            c,
            mode,
            arm,
            len(rs),
            rs[-1]["stop"] or ("exit" if rs[-1]["reward"] < 0 else "ok"),
            flush=True,
        )


def specs(folder, cases, modes):
    # Rotate first arm within both snapshot streams; alternate budget order by pair.
    for c in cases:
        index = (c - CASES.start) // 2
        order = list(modes)
        if index % 2:
            order.reverse()
        for mode in order:
            shift = (index + MODES.index(mode) * 2) % len(ARMS)
            for a in ARMS[shift:] + ARMS[:shift]:
                yield folder, c, a, mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=CASES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, specs(args.folder, args.cases, args.modes)))

"""Frozen depth trials using the R193 direct controller, with no core edits."""

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover184 as runner
from experiments.hover180 import CFG
from experiments.hover181_warm import preload
from experiments.hover191 import BLEND
from experiments.hover192 import CASES as HISTORICAL
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability194"
FRESH = range(194201, 194265)
CASES = (*HISTORICAL, *FRESH)
MAIN = ("ref", "d8", "d12", "d14", "d16", "d24")
WIDE = ("w12", "w14", "w16", "w24")
CLOCKS = ("ref", "clock")
PANELS = {"main": MAIN, "wide": ("clock", *WIDE)}


def config(arm):
    if arm not in (*MAIN, *WIDE, "clock"):
        raise ValueError(arm)
    depth = CFG.depth if arm in CLOCKS else int(arm[1:])
    cap = 24 if arm in WIDE else CFG.budget_cap
    return replace(CFG, depth=depth, budget_cap=cap, fit=False, interp_budget=0)


def run(c, arm, *, audit=False):
    cfg = config(arm)
    describe = runner.describe
    omitted = 0

    def details(p, d):
        nonlocal omitted
        assert p.c == cfg
        item = describe(p, d)
        item["q"] = [q for _, q in d.candidates]
        item["depths"] = [r["depths"] for r in d.passes]
        item["nodes"] = [r["nodes"] for r in d.passes]
        total = p.metrics["fine_build_budget_omitted_mass"]
        item["omitted"] = total - omitted
        omitted = total
        return item

    with patch.object(runner, "CFG", cfg), patch.object(runner, "describe", details):
        z = runner.run(
            c,
            "off_weighted",
            "audit" if audit else "main",
            engine="direct",
            control=BLEND,
            reuse=arm not in CLOCKS,
        )
    z.update(arm=arm, core=asdict(cfg), blend_rule=asdict(BLEND), optimized=arm not in CLOCKS)
    return z


def jobs(folder, arms, cases, audit):
    for i, c in enumerate(cases):
        shift = (i // 2 + i % 2) % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            if audit and arm in CLOCKS:
                continue
            yield folder, c, arm, audit


def job(spec):
    folder, c, arm, audit = spec
    path = folder / f"{'trace_' if audit else ''}{c}_{arm}.json.gz"
    if path.exists():
        return
    z = run(c, arm, audit=audit)
    _save(path, z)
    if audit:
        print("trace", c, arm, z["stop"], flush=True)
    else:
        rs = z["records"]
        print("flight", c, arm, len(rs), rs[-1]["stop"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--panel", choices=PANELS, default="main")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder, PANELS[args.panel], CASES, args.trace)))

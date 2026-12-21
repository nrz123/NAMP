"""Package original R184 measurements or validate all raw data and CSV summaries."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover184_stats import summarize
from benchmarks.hover184_verify import verify
from experiments.hover180 import CAP, CFG, read, snapshot
from experiments.hover184 import ARMS, CASES, LIMITS, MODES, ROOT, settings
from namp.training import _digest, _save


def config():
    variants = {}
    for arm in ARMS:
        cfg, planner = settings(arm)
        assert replace(cfg, fit=CFG.fit, interp_budget=CFG.interp_budget) == CFG
        variants[arm] = dict(
            fit=cfg.fit,
            interp_budget=cfg.interp_budget,
            root_only=getattr(planner, "fit_root_only", False),
        )
    return dict(
        core=asdict(CFG),
        variants=variants,
        cap=CAP,
        limits=LIMITS,
        grid="H",
        sources={g: _digest(read(snapshot(g))) for g in "ab"},
    )


def stage(folder, c):
    return {m: {a: read(folder / f"{c}_{m}_{a}.json.gz") for a in ARMS} for m in MODES}


def compare_actions(out, case, bundle):
    for mode in LIMITS:
        for a, b in combinations(ARMS, 2):
            x, y = [bundle[mode][k]["records"] for k in (a, b)]
            matched = 0
            difference = None
            for i, (r, s) in enumerate(zip(x, y), 1):
                if r["stop"] or s["stop"]:
                    break
                if not np.allclose(r["action"], s["action"], atol=1e-7, rtol=0):
                    difference = i
                    break
                matched += 1
            both = int(not x[0]["stop"] and not y[0]["stop"])
            out["actions"].append(
                dict(
                    case=case,
                    mode=mode,
                    reference=a,
                    arm=b,
                    both=both,
                    changed=int(difference == 1) if both else None,
                    matched=matched,
                    first_difference=difference,
                )
            )


def main(raw):
    out = defaultdict(list)
    meta = config()
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        if raw:
            data = stage(raw, c)
        else:
            rec = read(path)
            assert rec["meta"] == meta
            data = rec["data"]
        verify(out, c, data, meta["sources"])
        compare_actions(out, c, data)
        if raw:
            _save(path, dict(meta=meta, data=data))
    summarize(out)
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

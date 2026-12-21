"""封装 R182 原始记录并从存档独立核算配对终点。"""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_stats import stats
from benchmarks.hover182_verify import agree, check_frame, crosscheck, diagnose, replay
from experiments.hover180 import CAP, CFG, FINE, read, snapshot
from experiments.hover182 import CASES, LIMITS, ROOT, arms
from namp.training import _digest, _save


def paired_outcome(out, c, mode, grid, raw, rows):
    a, b = grid + "_full", grid + "_fine"
    x, y = rows[a], rows[b]
    assert raw[a]["used"] == raw[b]["used"]
    both = int(x["delivered"] and y["delivered"])
    different = None
    for j, (s, t) in enumerate(zip(raw[a]["records"], raw[b]["records"]), 1):
        if s["stop"] or t["stop"]:
            break
        if not np.allclose(s["action"], t["action"], atol=1e-7, rtol=0):
            different = j
            break

    def outcome(r):
        return next(k for k in ("ok", "exit", "cut", "timeout") if r[k])

    out["pairs"].append(
        dict(
            mode=mode,
            case=c,
            grid=grid,
            full=outcome(x),
            fine=outcome(y),
            both=both,
            same_first=int(different != 1) if both else None,
            first_difference=different,
            delta_ok=x["ok"] - y["ok"],
            delta_nodes=x["nodes"] - y["nodes"],
            delta_strict=x["strict"] - y["strict"],
            delta_executed=x["executed"] - y["executed"],
        )
    )


def verify(out, case, bundle, sources):
    ref = bundle["main"]["auto_full"]
    expected = arms(case)
    assert set(bundle["trace"]) == set(expected)
    trace = {}
    for arm in expected:
        tr = bundle["trace"][arm]
        check_frame(tr, ref, case, arm, sources)
        trace[arm] = diagnose(out, tr)
    for mode in LIMITS:
        raw = bundle[mode]
        assert set(raw) == set(expected + ["cem"])
        rows = {}
        for arm in [*expected, "cem"]:
            trial = raw[arm]
            check_frame(trial, ref, case, arm, sources)
            if arm != "cem":
                agree(trial["records"][0], bundle["trace"][arm])
            rows[arm] = replay(out, trial, mode, trace.get(arm))
            if mode != "main":
                crosscheck(trial, bundle["main"][arm])
        for a in expected:
            if a.endswith("_full"):
                paired_outcome(out, case, mode, a.split("_")[0], raw, rows)


def stage(folder, c):
    return {
        m: {
            a: read(folder / f"{c}_{m}_{a}.json.gz")
            for a in arms(c) + ([] if m == "trace" else ["cem"])
        }
        for m in (*LIMITS, "trace")
    }


def config():
    assert replace(FINE, max_scales=CFG.max_scales) == CFG and FINE.max_scales == 1
    return dict(
        full=asdict(CFG),
        fine=asdict(FINE),
        cap=CAP,
        limits=LIMITS,
        sources={g: _digest(read(snapshot(g))) for g in "ab"},
    )


def main(raw):
    out = defaultdict(list)
    meta = config()
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        if raw:
            bundle = stage(raw, c)
            verify(out, c, bundle, meta["sources"])
            _save(path, dict(meta=meta, data=bundle))
        else:
            rec = read(path)
            assert rec["meta"] == meta
            verify(out, c, rec["data"], meta["sources"])
    stats(out)
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

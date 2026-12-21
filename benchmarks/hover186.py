"""Rebuild paired trials from measured records and independently replay both fit policies."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_verify import crosscheck
from benchmarks.hover184 import config
from benchmarks.hover184_verify import check_meta, inspect, replay
from benchmarks.hover185 import compare, stage, summarize, verify
from experiments.hover180 import read
from experiments.hover185 import LIMITS
from experiments.hover186 import CASES, ENGINES, ROOT
from namp.reuse import MIN_BATCH
from namp.training import _save


def counters(out, case, engine, mode, timed):
    """Check all deltas. Only fully delivered decisions contribute to savings."""
    last = {}
    steps = priors = oracle = 0
    for r in timed["records"]:
        if r["stop"]:
            break
        steps += 1
        priors += r["metrics"]["prior_calls"]
        oracle += r["metrics"]["oracle_samples"]
        v = r["reuse"]
        assert all(isinstance(n, int) and n >= last.get(k, 0) for k, n in v.items())
        assert v["oracle_samples"] == oracle
        assert v["buffer_reuses"] + v["buffer_grows"] == v["graph_patches"]
        assert v["c_input_hits"] + v["c_input_builds"] == priors
        assert v["c_local_shared"] <= v["c_input_builds"]
        assert MIN_BATCH * v["batch_launches"] <= v["batch_queries"] <= oracle
        assert bool(v["batch_queries"]) == bool(v["batch_launches"])
        if engine == "cached":
            assert v["batch_launches"] == 0
        last = v
    if steps:
        out["reuse"].append(
            dict(
                case=case,
                engine=engine,
                mode=mode,
                steps=steps,
                priors=priors,
                **last,
                oracle_dispatches=oracle - last["batch_queries"] + last["batch_launches"],
                # R185 creates a local, adaptive and contextual SparseChain per prior.
                chain_builds=2 * last["c_input_builds"] - last["c_local_shared"],
            )
        )


def verify_all(out, case, data, meta):
    """Timed interpolation + all-cell fitting uses the separate full first-step trace."""
    tr = data["full"]
    for engine in ENGINES:
        trace = tr[engine]
        diag = inspect(defaultdict(list), trace)
        for mode in LIMITS:
            z = data["all_" + mode][engine]
            assert z["engine"] == engine
            check_meta(z, trace, case, "on_all", meta["sources"])
            row = replay(out, z, mode, trace, diag)
            row["arm"] = engine
        crosscheck(data["all_main"][engine], data["all_long"][engine])
    for a, b in combinations(ENGINES, 2):
        for mode in LIMITS:
            out["prefixes"].append(compare(case, mode, a, b, data["all_" + mode]))


def main(raw, *, cases=CASES, root=ROOT):
    base, full = defaultdict(list), defaultdict(list)
    meta = config()
    meta["variants"] = {k: meta["variants"][k] for k in ("off_root", "on_all")}
    meta.update(engines=list(ENGINES), min_batch=MIN_BATCH)
    if raw:
        root.mkdir(exist_ok=True)
    for c in cases:
        path = root / f"{c}.json.gz"
        if raw:
            data = stage(raw, c, ENGINES)
            for mode in LIMITS:
                data["all_" + mode] = {
                    e: read(raw / f"{c}_all_{mode}_{e}.json.gz") for e in ENGINES
                }
        else:
            rec = read(path)
            assert rec["meta"] == meta
            data = rec["data"]
        verify(
            base, c, {k: v for k, v in data.items() if not k.startswith("all_")}, meta, ENGINES
        )
        verify_all(full, c, data, meta)
        for out, prefix in ((base, ""), (full, "all_")):
            for mode in LIMITS:
                for engine in ENGINES[1:]:
                    counters(out, c, engine, mode, data[prefix + mode][engine])
        if raw:
            _save(path, dict(meta=meta, data=data))
    for out, prefix in ((base, ""), (full, "all_")):
        summarize(out, cases, ENGINES)
        for name, rows in out.items():
            verify_csv(root, prefix + name, rows, bool(raw))
        print("verified", prefix or "root", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

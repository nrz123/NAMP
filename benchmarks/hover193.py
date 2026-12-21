"""Recompute R193 timings, replay every physical step and check exact equivalence."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_stats import interval
from benchmarks.hover182_verify import check_path
from benchmarks.hover192 import metadata, play
from experiments.hover180 import CFG, Hover, read
from experiments.hover181 import stream
from experiments.hover192 import ROOT as PREVIOUS
from experiments.hover193 import ARMS, CASES, COUNTERS, FRESH, HISTORICAL, ROOT
from namp.training import _save


def audit(c, arm, z, meta):
    assert (z["case"], z["arm"], z["mode"], z["limit"]) == (c, arm, "main", meta["cpu"])
    assert z["source"] == meta["sources"][stream(c)] and z["used"] == z["H"]
    rs = z["records"]
    ok, value = play(c, rs)
    assert 0 <= z["init"] <= rs[0]["cpu"]
    rows = 0
    for i, r in enumerate(rs):
        m, t = r["metrics"], r["trace"]
        assert all(t[k] >= 0 for k in COUNTERS)
        assert not (
            r["fits"]
            or m["coarse_frontier_added"]
            or m["interpolated_points_built"]
            or r["direct"]["banks"]
            or r["direct"]["refinements"]
        )
        assert r["calls"] == m["oracle_samples"] + (0 if i else len(Hover.actions) + CFG.warmup)
        rows += m["oracle_samples"]
        assert rows == r["direct"]["rows"] == r["reuse"]["oracle_samples"]
        assert (
            len(r["q"]) == r["candidates"] >= len(Hover.actions) and np.isfinite(r["q"]).all()
        )
        assert len(r["paths"]) == m["complete_iterations"]
        check_path(r["paths"], "auto_full")
        assert m["prior_calls"] == sum(map(len, r["paths"])) >= t["prior_reused"]
        assert t["abstract_rows_built"] >= t["projected_rows_reused"]
        f, fe, b, be = r["work"]
        assert f == fe and b == be and f + b >= m["chain_expanded_nodes"]
        if arm == "reuse":
            assert b == t["coarse_suffix_expanded"]
        else:
            assert not (t["coarse_prefix_reused"] or t["prior_reused"])
    return dict(
        case=c,
        arm=arm,
        steps=len(rs),
        ok=ok,
        discounted=value,
        cpu_ms=sum(r["cpu"] * 1000 for r in rs),
        calls=sum(r["calls"] for r in rs),
        fine=sum(r["work"][0] for r in rs),
        coarse=sum(r["work"][2] for r in rs),
        searches=sum(r["metrics"]["prior_calls"] for r in rs),
        q_count=sum(len(r["q"]) for r in rs),
        **{k: sum(r["trace"][k] for r in rs) for k in COUNTERS},
    )


def check_pair(c, data):
    a, b = (data[k] for k in ARMS)
    for k in ("source", "used", "H", "origin", "h"):
        assert a[k] == b[k]
    fields = (
        "action",
        "decision",
        "q",
        "paths",
        "state",
        "calls",
        "reward",
        "revision",
        "final_blend",
        "blend",
        "direct",
        "candidates",
    )
    for step, (x, y) in enumerate(zip(a["records"], b["records"], strict=True)):
        for k in fields:
            assert x[k] == y[k], (c, step, k)
        n = y["trace"]["coarse_prefix_reused"]
        assert x["work"][:2] == y["work"][:2] and x["work"][2] == y["work"][2] + n
        assert x["metrics"] == dict(
            y["metrics"], chain_expanded_nodes=y["metrics"]["chain_expanded_nodes"] + n
        )
        assert x["trace"]["abstract_rows_built"] == y["trace"]["abstract_rows_built"]
    if c in HISTORICAL:
        old = read(PREVIOUS / f"{c}.json.gz")["flights"]["full"]
        for x, y in zip(old["records"], a["records"], strict=True):
            for k in (*fields, "work", "metrics"):
                assert (
                    x[k] == y[k] if k != "q" else x["audit"]["q"] == y[k][: len(Hover.actions)]
                ), (c, k)


def summarize(name, cases, rows, times):
    results = []
    by_arm = {}
    for arm in ARMS:
        subset = [r for r in rows if r["case"] in cases and r["arm"] == arm]
        assert [r["case"] for r in subset] == list(cases)
        by_arm[arm] = np.array([r["cpu_ms"] / r["steps"] for r in subset])
        t = np.array([v for c in cases for v in times[c, arm]])
        sums = {
            k: sum(r[k] for r in subset)
            for k in subset[0]
            if k not in ("case", "arm", "discounted", "cpu_ms")
        }
        assert len(t) == sums["steps"]
        results.append(
            dict(
                panel=name,
                arm=arm,
                flights=len(cases),
                **sums,
                actual_c=sums["searches"] - sums["prior_reused"],
                row_builds=sums["abstract_rows_built"] - sums["projected_rows_reused"],
                mean_ms=float(t.mean()),
                median_ms=float(np.median(t)),
                p95_ms=float(np.quantile(t, 0.95)),
                within150=int((t <= 150).sum()),
            )
        )
    a, b = results
    diff = by_arm["original"] - by_arm["reuse"]
    gain = dict(
        panel=name,
        faster=int((diff > 0).sum()),
        percent=100 * (1 - b["mean_ms"] / a["mean_ms"]),
        **interval(cases, diff.tolist()),
    )
    return results, gain


def probe(raw):
    path = ROOT / "probe.json.gz"
    logs = read(raw / path.name if raw else path)
    assert [z["case"] for z in logs] == list(FRESH)
    by_case = []
    for z in logs:
        c = z["case"]
        first = read(ROOT / f"{c}.json.gz")["flights"]["reuse"]["records"][0]
        assert z["decision"] == first["decision"]
        samples = z["samples"]
        assert [r["slot"] for r in samples] == list(range(first["metrics"]["prior_calls"]))
        assert all(
            0 <= r["prefix"] <= r["steps"] and min(r["repeat_ns"], r["reuse_ns"]) > 0
            for r in samples
        )
        prefix = sum(r["prefix"] for r in samples)
        steps = sum(r["steps"] for r in samples)
        assert (
            prefix == first["trace"]["coarse_prefix_reused"]
            and steps - prefix == first["work"][2]
        )
        by_case.append(
            dict(
                case=c,
                chains=len(samples),
                prefix=prefix,
                steps=steps,
                with_prefix=sum(r["prefix"] > 0 for r in samples),
                repeat_ms=sum(r["repeat_ns"] for r in samples) / 1e6,
                reuse_ms=sum(r["reuse_ns"] for r in samples) / 1e6,
            )
        )
    if raw:
        _save(path, logs)
    verify_csv(ROOT, "probe", by_case, bool(raw))
    print(
        "first-step isolated propagation (ms)",
        interval(FRESH, [r["repeat_ms"] - r["reuse_ms"] for r in by_case]),
    )


def main(raw):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    meta = metadata()
    rows, times, panels, changes = [], {}, [], []
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        if raw:
            data = {k: read(raw / f"{c}_{k}.json.gz") for k in ARMS}
        else:
            package = read(path)
            assert package["meta"] == meta
            data = package["flights"]
        assert set(data) == set(ARMS)
        for arm in ARMS:
            z = data[arm]
            rows.append(audit(c, arm, z, meta))
            times[c, arm] = [1000 * r["cpu"] for r in z["records"]]
        check_pair(c, data)
        if raw:
            _save(path, dict(meta=meta, flights=data))
    for label, cases in [("R192", HISTORICAL), ("fresh", FRESH), ("all", CASES)]:
        summary, gain = summarize(label, cases, rows, times)
        panels.extend(summary)
        changes.append(gain)
        print(gain)
    for key, table in (("episodes", rows), ("summary", panels), ("gain", changes)):
        verify_csv(ROOT, key, table, bool(raw))
    probe(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

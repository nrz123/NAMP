"""核对冻结来源、闭环与初次决策重放并生成 R181 配对统计。"""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median

import numpy as np

from benchmarks.arrival_audit import sign_test
from benchmarks.flight_trials import verify_csv
from benchmarks.hover180 import execute
from benchmarks.hover181_trace import check_trace, geometry
from experiments.hover180 import Hover, read
from experiments.hover181 import (
    ARMS,
    CAP,
    CASES,
    CFG,
    FINE,
    LIMIT,
    ROOT,
    snapshot,
    stream,
    width,
)
from namp.training import _digest, _save

MODES = ("calls", "cpu", "warm")


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    bound = 0.0
    probs = [None] * len(values)
    for i, k in enumerate(order):
        bound = max(bound, min(1.0, values[k] * (len(order) - i)))
        probs[k] = bound
    return probs


def paired(delta):
    a = np.asarray(delta)
    assert a.shape == (32,)
    rng = np.random.default_rng(181)
    draws = [a[j::2][rng.integers(16, size=(10000, 16))].mean(axis=1) for j in (0, 1)]
    lo, hi = np.quantile((draws[0] + draws[1]) / 2, [0.025, 0.975])
    return dict(delta=mean(delta), lo=lo, hi=hi)


def replay(out, z, ref, sources):
    c = z["case"]
    e = Hover(c)
    arm, mode = z["arm"], z["mode"]
    rs = z["records"]
    assert rs and len(rs) <= len(ref["records"]) <= e.limit
    if arm != "cem":
        assert z["source"] == sources[stream(c)]
        assert np.array_equal(width(arm, z["h"], z["H"]), z["used"])
        for k in ("origin", "h", "H", "used"):
            assert z[k] == ref[k]
    stop = rs[-1]["stop"]
    for i, r in enumerate(rs):
        assert 0 <= r["calls"] <= CAP and r["cpu"] >= 0
        if r["stop"]:
            assert i == len(rs) - 1 and not e.event(e.s) and "action" not in r
            if r["stop"] == "calls":
                assert r["calls"] == CAP
            else:
                assert r["stop"] == "cpu" and mode != "calls"
            break
        assert mode == "calls" or r["cpu"] <= LIMIT
        base = ref["records"][i]
        for k in ("action", "calls", "state", "metrics", "paths"):
            assert r.get(k) == base.get(k), (c, arm, mode, i, k)
        if arm != "cem":
            m = r["metrics"]
            assert 3 <= len(r["paths"]) == m["complete_iterations"] <= 4
            assert (arm == "fine") == (m["prior_calls"] == 0)
            assert m["prior_calls"] == sum(map(len, r["paths"]))
            assert r["calls"] == m["oracle_samples"] + (0 if i else CFG.warmup + len(e.actions))
        execute(e, r)
    assert stop or e.steps == e.limit or e.event(e.s)

    def metric(k):
        return sum(r.get("metrics", {}).get(k, 0) for r in rs)

    row = dict(
        case=c,
        arm=arm,
        mode=mode,
        stream=stream(c),
        ok=int(e.steps == e.limit and not e.event(e.s)),
        exit=int(bool(e.event(e.s))),
        cut=int(stop == "calls"),
        timeout=int(stop == "cpu"),
        first_stop=int(bool(rs[0]["stop"])),
        steps=e.steps,
        attempts=len(rs),
        calls=sum(r["calls"] for r in rs),
        peak=max(r["calls"] for r in rs),
        init=z["init"],
        first_cpu=rs[0]["cpu"],
        compute=rs[0]["cpu"] - z["init"],
        cpu=sum(r["cpu"] for r in rs),
        wall=sum(r["wall"] for r in rs),
        max_cpu=max(r["cpu"] for r in rs),
        priors=metric("prior_calls"),
        restored=metric("restored_puct_context_hits"),
    )
    assert row["ok"] + row["exit"] + row["cut"] + row["timeout"] == 1
    out["episodes"].append(row)


def results(out):
    index = {}
    for mode in MODES:
        for arm in ARMS:
            rows = [r for r in out["episodes"] if r["mode"] == mode and r["arm"] == arm]
            assert [r["case"] for r in rows] == list(CASES)
            index[mode, arm] = rows
            attempts = sum(r["attempts"] for r in rows)
            out["summary"].append(
                dict(
                    mode=mode,
                    arm=arm,
                    n=len(rows),
                    a=sum(r["ok"] for r in rows[::2]),
                    b=sum(r["ok"] for r in rows[1::2]),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in (
                            "ok",
                            "exit",
                            "cut",
                            "timeout",
                            "first_stop",
                            "attempts",
                            "priors",
                            "restored",
                        )
                    },
                    **{
                        k: mean(r[k] for r in rows)
                        for k in ("init", "first_cpu", "compute", "steps")
                    },
                    **{k: sum(r[k] for r in rows) / attempts for k in ("calls", "cpu", "wall")},
                    slowest=max(r["max_cpu"] for r in rows),
                )
            )
            if mode == "calls":
                for limit in (1, 1.5, 2, 2.5, 3, 3.5, 4):
                    out["deadlines"].append(
                        dict(
                            arm=arm,
                            seconds=limit,
                            ok=sum(r["ok"] and r["max_cpu"] <= limit for r in rows),
                        )
                    )
    for mode in MODES:
        for arm in ("wide", "auto", "fine", "cem"):
            delta = [
                a["ok"] - b["ok"]
                for a, b in zip(index[mode, arm], index[mode, "base"], strict=True)
            ]
            out["paired"].append(
                dict(
                    mode=mode,
                    arm=arm,
                    wins=delta.count(1),
                    losses=delta.count(-1),
                    **paired(delta),
                    p=sign_test(delta),
                    holm=None,
                )
            )
    primary = [r for r in out["paired"] if r["arm"] in ("wide", "auto") and r["mode"] != "warm"]
    for r, p in zip(primary, holm([r["p"] for r in primary]), strict=True):
        r["holm"] = p
    traces = {a: [r for r in out["trace"] if r["arm"] == a] for a in ARMS[:-1]}
    for a, items in traces.items():
        stats = {
            k: mean(t[k] for t in items if t[k] is not None)
            for k in items[0]
            if k not in ("case", "arm", "complete")
        }
        out["costs"].append(
            dict(arm=a, n=len(items), complete=sum(t["complete"] for t in items), **stats)
        )
        if a != "base":
            for k in ("nodes", "calls", "same_product", "cpu_ms", "pos_error", "unique"):
                out["effects"].append(
                    dict(
                        arm=a,
                        metric=k,
                        **paired(
                            [t[k] - u[k] for t, u in zip(items, traces["base"], strict=True)]
                        ),
                    )
                )
    for axis in dict.fromkeys(r["axis"] for r in out["axes"]):
        items = [r for r in out["axes"] if r["axis"] == axis]
        out["resolution"].append(
            dict(
                axis=axis,
                clipped=sum(r["factor"] > 1 for r in items),
                **{k: median(r[k] for r in items) for k in ("h", "H", "factor")},
            )
        )


def main(raw):
    assert replace(FINE, max_scales=CFG.max_scales) == CFG
    sources = {s: _digest(read(snapshot(s))) for s in "ab"}
    out = defaultdict(list)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        if raw:
            bundle = {
                m: {
                    a: read(raw / f"{c}_{m}_{a}.json.gz")
                    for a in (ARMS[:-1] if m == "trace" else ARMS)
                }
                for m in (*MODES, "trace")
            }
            _save(path, dict(bundle=bundle, config=asdict(CFG), cap=CAP, deadline=LIMIT))
        data = read(path)
        assert (
            data["config"] == asdict(CFG) and data["cap"] == CAP and data["deadline"] == LIMIT
        )
        bundle = data["bundle"]
        for mode in MODES:
            for a in ARMS:
                z = bundle[mode][a]
                assert (c, a, mode) == (z["case"], z["arm"], z["mode"])
                if a != "cem":
                    for k in ("h", "H", "origin"):
                        assert z[k] == bundle["calls"]["base"][k]
                replay(out, z, bundle["calls"][a], sources)
        for a in ARMS[:-1]:
            check_trace(out, bundle["calls"][a], bundle["trace"][a])
        geometry(out, c, bundle["trace"]["base"])
    results(out)
    for k, data in out.items():
        verify_csv(ROOT, k, data, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

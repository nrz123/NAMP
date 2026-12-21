"""Reproduce the depth-only comparisons from archived flight and path records."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover180 import execute
from benchmarks.hover181 import holm
from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover182_verify import check_path
from benchmarks.hover192 import metadata, play, ranking
from benchmarks.hover194_paths import audit_trace, by_level, check_trace, long_paths
from experiments.hover180 import CAP, CFG, Hover, read
from experiments.hover181 import stream
from experiments.hover192 import ROOT as R192
from experiments.hover193 import ROOT as R193
from experiments.hover194 import (
    CASES,
    CLOCKS,
    FRESH,
    HISTORICAL,
    MAIN,
    PANELS,
    ROOT,
    WIDE,
    config,
)
from namp.training import _save

ARMS = tuple(a for panel in PANELS.values() for a in panel)
SAME = (
    "decision",
    "action",
    "calls",
    "state",
    "reward",
    "q",
    "paths",
    "depths",
    "nodes",
    "revision",
    "omitted",
)
PRIMARY = ("ok", "fine_strict", "hit")


def stage(raw, c):
    data = dict(
        flights={a: read(raw / f"{c}_{a}.json.gz") for a in ARMS},
        traces={a: read(raw / f"trace_{c}_{a}.json.gz") for a in ARMS if a not in CLOCKS},
    )
    # The timed flight contains the full counters. Only the matching
    # decision digest is needed from the independent graph replay.
    for t in data["traces"].values():
        t["details"] = {"decision": t["details"]["decision"]}
    if c in FRESH:
        data["labels"] = [
            read(raw / f"return_{c}_{j}.json.gz") for j in range(len(Hover.actions))
        ]
    return data


def check_run(c, arm, z, base, meta):
    cfg = config(arm)
    assert z["case"] == c and z["arm"] == arm and z["optimized"] == (arm not in CLOCKS)
    assert z["limit"] == meta["cpu"] and z["mode"] == "main"
    assert z["source"] == meta["sources"][stream(c)] and z["blend_rule"] == meta["blend"]
    assert z["core"] == asdict(cfg)
    assert z["used"] == z["H"] and all(z[k] == base[k] for k in ("used", "h", "origin"))
    rs = z["records"]
    e = Hover(c)
    assert 0 < len(rs) <= e.limit and rs[0]["cpu"] >= z["init"] >= 0
    score = 0.0
    rounds = omitted = 0
    for i, r in enumerate(rs):
        assert 0 <= r["calls"] <= CAP and r["cpu"] >= 0
        if r["stop"]:
            assert i == len(rs) - 1 and r["stop"] in ("cpu", "calls")
            assert r["stop"] != "calls" or r["calls"] == CAP
            break
        assert r["cpu"] <= meta["cpu"]
        execute(e, r)
        score += e.gamma ** (i + 1) * r["reward"]
        m = r["metrics"]
        assert r["calls"] == m["oracle_samples"] + (0 if i else len(e.actions) + CFG.warmup)
        assert not (
            m["coarse_frontier_added"]
            or m["interpolated_points_built"]
            or r["fits"]
            or r["direct"]["banks"]
            or r["direct"]["refinements"]
        )
        assert len(r["q"]) == r["candidates"] >= len(e.actions) and np.isfinite(r["q"]).all()
        assert len(r["paths"]) == m["complete_iterations"]
        check_path(r["paths"], "auto_full")
        assert m["prior_calls"] == sum(map(len, r["paths"]))
        for ns, ds, path in zip(r["nodes"], r["depths"], r["paths"], strict=True):
            assert len(ns) == len(ds) == 1 + len(path)
            assert all(
                1 <= n <= cfg.budget_cap and 0 <= d <= min(cfg.depth, n - 1)
                for n, d in zip(ns, ds, strict=True)
            )
            assert all(x >= y for x, y in zip(ns, ns[1:]))
        rounds += len(r["paths"])
        assert 0 <= r["omitted"] <= len(r["paths"]) and r["omitted"] == int(r["omitted"])
        omitted += int(r["omitted"])
    stopped = rs[-1]["stop"]
    assert stopped or e.event(e.s) or e.steps == e.limit
    return dict(
        case=c,
        arm=arm,
        cap=cfg.budget_cap,
        depth=cfg.depth,
        attempts=len(rs),
        ok=int(not stopped and e.event(e.s) == 0),
        timeout=int(bool(stopped)),
        discounted=None if stopped else score,
        calls=sum(r["calls"] for r in rs),
        cpu_ms=1000 * sum(r["cpu"] for r in rs),
        max_calls=max(r["calls"] for r in rs),
        max_cpu_ms=1000 * max(r["cpu"] for r in rs),
        rounds=rounds,
        omitted=omitted,
        fine_adv=sum(r["work"][0] for r in rs),
        coarse_adv=sum(r["work"][2] for r in rs),
    )


def labels(c, data):
    if c in HISTORICAL:
        old = read(R192 / f"{c}.json.gz")
        labels = old["returns"][: len(Hover.actions)]
    else:
        labels = data["labels"]
    base = data["flights"]["d12"]
    gains = []
    success = []
    logs = []
    for j, (a, z) in enumerate(zip(Hover.actions, labels, strict=True)):
        assert c == z["case"] and z["source"] == base["source"]
        assert z["q"] == base["records"][0]["q"][: len(Hover.actions)]
        rs = z["records"]
        assert a == z["action"] == rs[0]["action"]
        ok, value = play(c, rs, True)
        if a == base["records"][0]["action"]:
            assert [r["action"] for r in rs] == [r["action"] for r in base["records"]]
        gains.append(value)
        success.append(ok)
        logs.append(
            dict(
                case=c,
                index=j,
                ok=ok,
                discounted=value,
                steps=len(rs),
                calls=sum(r["calls"] for r in rs),
                cpu_ms=1000 * sum(r["cpu"] for r in rs),
            )
        )
    return np.array(gains), success, logs


def agreement(c, z, other, keys):
    assert len(z["records"]) == len(other["records"])
    for step, (x, y) in enumerate(zip(z["records"], other["records"], strict=True)):
        for k in keys:
            assert x[k] == y[k], (c, z["arm"], step, k)


def verify(c, data, meta, out):
    f, t = data["flights"], data["traces"]
    assert set(f) == set(ARMS) and set(t) == set(ARMS) - set(CLOCKS)
    base = f["d12"]
    if c in HISTORICAL:
        agreement(
            c,
            base,
            read(R193 / f"{c}.json.gz")["flights"]["reuse"],
            [k for k in SAME if k not in ("nodes", "depths", "omitted")],
        )
    values, ok, log = labels(c, data)
    out["labels"].extend(log)
    base_levels, base_paths = audit_trace(base, t["d12"])
    for arm in ARMS:
        z = f[arm]
        stats = check_run(c, arm, z, base, meta)
        first = z["records"][0]
        if arm in CLOCKS:
            agreement(c, z, base, SAME)
            paths = base_paths
        elif arm in MAIN and arm != "d8":
            # Reuse the horizon replay only after checking the complete
            # first-step graphs and every timed decision against the base.
            if arm != "d12":
                agreement(c, z, base, SAME)
                check_trace(z, t[arm])
                assert t[arm]["graphs"] == t["d12"]["graphs"]
            paths = base_paths
            out["_layers"].extend(dict(r, arm=arm) for r in base_levels)
        else:
            levels, paths = audit_trace(z, t[arm])
            out["_layers"].extend(levels)
        stats.update(paths)
        order = ranking(first["q"][: len(Hover.actions)], values, ok)
        stats.update(order)
        stats["new_action"] = int(first["action"] != base["records"][0]["action"])
        stats["new_top"] = int(
            order["top"] != np.argmax(base["records"][0]["q"][: len(Hover.actions)])
        )
        stats["per_step"] = stats["cpu_ms"] / stats["attempts"]
        out["episodes"].append(stats)
        out["_times"][c, arm] = [1000 * r["cpu"] for r in z["records"]]


def summary(name, arm, rows, times):
    def total(k):
        return sum(r[k] for r in rows)

    def average(k):
        return mean(r[k] for r in rows)

    t = np.array([v for r in rows for v in times[r["case"], arm]])
    attempts = total("attempts")
    assert len(t) == attempts
    return dict(
        panel=name,
        arm=arm,
        n=len(rows),
        steps=attempts,
        **{
            k: total(k)
            for k in (
                "ok",
                "timeout",
                "rounds",
                "omitted",
                "over12",
                "hit",
                "top3",
                "success",
                "new_action",
                "new_top",
            )
        },
        **{
            k: average(k)
            for k in (
                "fine_raw",
                "fine_strict",
                "fine_max",
                "top_raw",
                "top_strict",
                "fine_executed",
                "top_executed",
                "delivered",
                "fine_realized",
                "top_realized",
                "realized_max",
                "loss",
                "concordance",
            )
        },
        calls=total("calls"),
        per_step_calls=total("calls") / attempts,
        peak_calls=max(r["max_calls"] for r in rows),
        fine_adv=total("fine_adv") / attempts,
        coarse_adv=total("coarse_adv") / attempts,
        mean_ms=float(t.mean()),
        median_ms=float(np.median(t)),
        p95_ms=float(np.quantile(t, 0.95)),
        peak_ms=float(t.max()),
        within150=int((t <= 150).sum()),
        within150_rate=float((t <= 150).mean()),
    )


def contrast(name, cases, left, right, metric, index):
    diff = [index[c, left][metric] - index[c, right][metric] for c in cases]
    return dict(
        panel=name,
        left=left,
        right=right,
        metric=metric,
        **interval(cases, diff),
        positive=sum(x > 0 for x in diff),
        negative=sum(x < 0 for x in diff),
        ties=sum(x == 0 for x in diff),
        p=signed_p(diff),
        holm=None,
    )


def summarize(out):
    index = {(r["case"], r["arm"]): r for r in out["episodes"]}
    assert len(index) == len(CASES) * len(ARMS)
    for name, cases in [("R192", HISTORICAL), ("fresh", FRESH), ("all", CASES)]:
        table = {}
        for arm in ARMS:
            records = [index[c, arm] for c in cases]
            table[arm] = summary(name, arm, records, out["_times"])
            if arm not in CLOCKS:
                layer = [r for r in out["_layers"] if r["case"] in cases and r["arm"] == arm]
                out["levels"].extend(by_level(name, arm, layer))
                counts = long_paths(name, arm, layer)
                assert counts["strict_cases"] == table[arm]["over12"]
                out["long_paths"].append(counts)
        for arm, r in table.items():
            ref = table["clock" if arm in WIDE or arm == "clock" else "ref"]
            r.update(
                reference=ref["arm"],
                ms_left=ref["mean_ms"] - r["mean_ms"],
                extra_predictions=r["per_step_calls"] - ref["per_step_calls"],
            )
            out["summary"].append(r)
        for left, right in [
            ("d12", "ref"),
            ("d12", "d8"),
            ("d14", "d12"),
            ("d16", "d12"),
            ("d24", "d12"),
            ("w12", "d12"),
            ("w14", "w12"),
            ("w16", "w12"),
            ("w24", "w12"),
            *((arm, "d12") for arm in WIDE[1:]),
            *((arm, "clock") for arm in WIDE),
        ]:
            timing = right in CLOCKS
            metrics = (
                ("per_step",)
                if timing
                else (
                    *PRIMARY,
                    "top_strict",
                    "delivered",
                    "realized_max",
                    "success",
                    "loss",
                    "concordance",
                    "per_step",
                )
            )
            pairs = [contrast(name, cases, left, right, k, index) for k in metrics]
            if name == "fresh" and (left, right) in [("d14", "d12"), ("w14", "w12")]:
                family = [z for z in pairs if z["metric"] in PRIMARY]
                for row, p in zip(family, holm([z["p"] for z in family]), strict=True):
                    row["holm"] = p
            out["paired"].extend(pairs)
        print(
            name,
            [
                (a, r["ok"], r["hit"], round(r["fine_strict"], 3), round(r["mean_ms"], 1))
                for a, r in table.items()
            ],
        )


def main(raw):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    meta = metadata()
    out = defaultdict(list)
    out["_times"] = {}
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        data = stage(raw, c) if raw else read(path)
        verify(c, data, meta, out)
        if raw:
            _save(path, data)
    summarize(out)
    del out["_times"], out["_layers"]
    for k, rows in out.items():
        verify_csv(ROOT, k, rows, bool(raw))
    print("verified", {k: len(rows) for k, rows in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)

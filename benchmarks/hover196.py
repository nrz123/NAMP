"""Rebuild R196 from each frozen flight, first decision graph and physical reference."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover180 import execute
from benchmarks.hover182_verify import check_path
from benchmarks.hover192 import metadata, ranking
from benchmarks.hover194 import SAME, agreement, labels
from benchmarks.hover196_paths import audit
from experiments.hover180 import CAP, Hover, read
from experiments.hover181 import stream
from experiments.hover194 import FRESH
from experiments.hover194 import ROOT as R194
from experiments.hover195 import NEW as BATCH195
from experiments.hover195 import ROOT as R195
from experiments.hover196 import ARMS, CASES, HISTORY, NEW, ROOT, config
from namp.training import _save


def stage(folder, c):
    z = dict(
        flights={a: read(folder / f"{c}_{a}.json.gz") for a in ARMS},
        traces={a: read(folder / f"trace_{c}_{a}.json.gz") for a in ARMS},
    )
    for t in z["traces"].values():
        t["details"] = {"decision": t["details"]["decision"]}
    if c in NEW:
        z["labels"] = [
            read(folder / f"return_{c}_{j}.json.gz") for j in range(len(Hover.actions))
        ]
    return z


def flight(c, a, z, base, meta):
    p, q, enabled = ARMS[a]
    cfg = config(a)
    assert (z["case"], z["arm"], z["mode"], z["limit"]) == (c, a, "main", meta["cpu"])
    assert z["source"] == meta["sources"][stream(c)] and z["blend_rule"] == meta["blend"]
    assert z["core"] == asdict(cfg) and z["fine_depth"] == p and cfg.depth == q
    assert z["matrix_coarse"] == (a != "base") and z["optimized"]
    assert z["used"] == z["H"] and all(z[k] == base[k] for k in ("used", "h", "origin"))
    assert cfg.independent_interp and cfg.nearest_g == 3 and cfg.interp_budget == 4 * enabled
    e, rs = Hover(c), z["records"]
    assert 0 < len(rs) <= e.limit and rs[0]["cpu"] >= z["init"] >= 0
    rounds = inserted = over = useful = longer = max_depth = prior = 0
    score = 0.0
    for i, r in enumerate(rs):
        assert 0 <= r["calls"] <= CAP and r["cpu"] >= 0
        if r["stop"]:
            assert i == len(rs) - 1 and r["stop"] in ("cpu", "calls")
            break
        assert r["cpu"] <= meta["cpu"]
        execute(e, r)
        score += e.gamma ** (i + 1) * r["reward"]
        m = r["metrics"]
        assert r["calls"] == m["oracle_samples"] + (0 if i else len(e.actions) + cfg.warmup)
        assert not (
            m["coarse_frontier_added"]
            or r["direct"]["banks"]
            or r["direct"]["refinements"]
            or r["fits"]
        )
        assert len(r["q"]) == r["candidates"] >= len(e.actions) and np.isfinite(r["q"]).all()
        assert len(r["paths"]) == m["complete_iterations"]
        check_path(r["paths"], "auto_full")
        assert m["prior_calls"] == sum(map(len, r["paths"]))
        prior += m["prior_calls"]
        add = sum(map(sum, r["added"]))
        assert m["interpolated_points_built"] == add
        inserted += add
        for ns, ds, ls, ins, path in zip(
            r["nodes"], r["depths"], r["lengths"], r["added"], r["paths"], strict=True
        ):
            rounds += 1
            assert len(ns) == len(ds) == len(ls) == len(ins) == 1 + len(path) == cfg.max_scales
            assert ins[0] == 0 and 1 <= ns[0] <= min(p + 1, cfg.budget_cap)
            for j, (n, d, length, count) in enumerate(zip(ns, ds, ls, ins, strict=True)):
                assert 0 <= d <= length <= min(n, q if j else p)
                if j:
                    assert 0 <= count <= cfg.interp_budget and 1 <= n - count <= ns[j - 1]
            depth = max(ls[1:])
            max_depth = max(max_depth, depth)
            if depth > p + 1:
                over += 1
                useful += int(p + 2 <= e.limit - i)
            longer += int(depth > 12)
    stopped = rs[-1]["stop"]
    assert stopped or e.event(e.s) or e.steps == e.limit
    return dict(
        case=c,
        arm=a,
        p=p,
        q=q,
        n=len(rs),
        ok=int(not stopped and not e.event(e.s)),
        timeout=int(bool(stopped)),
        discounted=None if stopped else score,
        rounds=rounds,
        inserted=inserted,
        over=over,
        in_time=useful,
        longer=longer,
        max_depth=max_depth,
        prior=prior,
        calls=sum(r["calls"] for r in rs),
        cpu_ms=sum(r["cpu"] for r in rs) * 1000,
        first_calls=rs[0]["calls"],
        first_ms=rs[0]["cpu"] * 1000,
        nodes=sum(sum(s) for r in rs if not r["stop"] for s in r["nodes"]),
        adv=sum(r["work"][2] for r in rs),
    )


def verify(c, data, meta, out):
    f, t = data["flights"], data["traces"]
    assert set(f) == set(t) == set(ARMS)
    base = f["base"]
    agreement(c, base, f["off12"], SAME)
    lab = dict(flights={"d12": base})
    if c in HISTORY:
        prev = read(R195 / f"{c}.json.gz")
        for a, b in (("base", "base"), ("off8", "bridge8"), ("off6", "bridge6")):
            agreement(c, f[a], prev["flights"][b], SAME)
        if c in FRESH:
            lab["labels"] = read(R194 / f"{c}.json.gz")["labels"]
        elif c in BATCH195:
            lab["labels"] = prev["labels"]
    else:
        lab["labels"] = data["labels"]
    gain, ok, log = labels(c, lab)
    out["labels"].extend(log)
    for k in ("6", "8", "12"):
        left, right = (t[a + k]["graphs"][0] for a in ("off", "on"))
        assert left[0] == right[0] and left[1]["exp"] == right[1]["exp"]
    assert t["on6"]["graphs"][0][0] == t["long6"]["graphs"][0][0]
    # Archive serialization sorts keys. Use the same order as the original trials.
    for a in ARMS:
        z = f[a]
        row = flight(c, a, z, base, meta)
        r = z["records"][0]
        counts = t[a]["counts"]
        assert sum(counts.get(k, 0) for k in ("covered", "missing")) == sum(
            map(sum, r["added"])
        )
        assert all(z[k] == t[a][k] for k in ("fine_depth", "matrix_coarse"))
        row.update(ranking(r["q"][: len(Hover.actions)], gain, ok))
        row.update(audit(z, t[a], t["base"], out["errors"]))
        row.update(
            step_calls=row["calls"] / row["n"],
            step_ms=row["cpu_ms"] / row["n"],
            changed=int(r["action"] != base["records"][0]["action"]),
        )
        out["episodes"].append(row)
        out["_times"][c, a] = [r["cpu"] * 1000 for r in z["records"]]
        out["_peak"][c, a] = max(r["calls"] for r in z["records"])


def main(raw):
    from benchmarks.hover196_stats import summarize

    if not __debug__:
        raise RuntimeError("Enable assertions for the replay checks")
    out = defaultdict(list)
    meta = metadata()
    out["_times"], out["_peak"] = {}, {}
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        data = stage(raw, c) if raw else read(path)
        verify(c, data, meta, out)
        if raw:
            _save(path, data)
    summarize(out)
    del out["_times"], out["_peak"]
    for k, v in out.items():
        verify_csv(ROOT, k, v, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    main(ap.parse_args().raw)

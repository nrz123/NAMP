"""Recompute first-decision horizons and replay the recorded flights without calling a planner."""

from statistics import mean

import numpy as np

from benchmarks.hover180 import execute
from benchmarks.hover180_paths import command, horizon, key
from benchmarks.hover182_verify import check_path, crosscheck
from experiments.hover180 import CAP, CFG, Hover
from experiments.hover181 import stream
from experiments.hover184 import ARMS, LIMITS
from namp.coordinates import FineFrame, nearest_vertex

DEPTH = ("raw", "direct", "strict", "executed")


def check_meta(z, ref, c, arm, sources):
    assert (z["case"], z["arm"]) == (c, arm)
    assert z["source"] == sources[stream(c)]
    assert z["used"] == z["H"]
    for k in ("origin", "H", "h"):
        assert z[k] == ref[k]


def first_support(e, frame, levels):
    """Explain a zero strict prefix at the top scale. One reason per iteration."""
    top = levels[-1]
    root = top["root"]
    point = top["points"][root]
    if not top["rows"]:
        physical = frame.physical([v * 2**x for v, x in zip(point, top["exp"], strict=True)])
        assert e.region_anchor(physical) == -1.0 and not e.event(e.s)
        return "anchor"
    edges = next(edges for i, d, edges in top["rows"] if i == root and d == 1)
    src, action = command(levels, root)
    if action is None:
        return "inferred"
    if src != nearest_vertex(frame.local(e.s)):
        return "other_source"
    s = e.transition(e.s, action)
    y = key(frame, levels, s)
    codes = {code for k, code, w in edges if k is not None and tuple(k) == y and w > 0}
    if e.event(s) in codes:
        return "supported"
    if codes:
        return "event"
    if y == tuple(point):
        return "same_cell"
    return "absent"


def inspect(out, z):
    c = z["case"]
    arm = z["arm"]
    e = Hover(c)
    frame = FineFrame(z["used"], z["origin"])
    count = z["counts"]
    done = z["stop"] is None
    assert 0 < z["calls"] <= CAP and len(z["work"]) == 4
    if not done:
        assert (
            z["stop"] == "calls"
            and z["calls"] == CAP
            and not z["graphs"]
            and z["action"] is None
        )
    else:
        check_path(z["paths"], arm)
        assert len(z["graphs"]) == len(z["paths"])
        assert count.get("solves", 0) == z["details"]["fits"]
        assert len(z["candidates"]) == z["details"]["candidates"]
        assert z["action"] in [v[0] for v in z["candidates"]]
    if arm.startswith("off"):
        assert count.get("covered", 0) + count.get("missing", 0) == 0
    if arm == "off_weighted":
        # Weighted controls can add a candidate anywhere without a curve fit.
        assert not count.get("solves", 0)
    elif not arm.endswith("all"):
        assert count.get("other_extra", 0) == 0
    if arm.endswith("none"):
        assert not count.get("solves", 0) and not count.get("root_extra", 0)
    top = []
    for it, (gs, path) in enumerate(zip(z["graphs"], z["paths"], strict=True), 1):
        assert [list(g["exp"]) for g in gs[1:]] == path
        assert list(gs[0]["exp"]) == [0] * 12
        for g in gs:
            assert len(g["src"]) == len(g["points"])
            for i, depth, edges in g["rows"]:
                assert 0 <= i < len(g["points"]) and 1 <= depth <= CFG.depth
                assert abs(sum(edge[2] for edge in edges) - 1) < 1e-9
        if arm.startswith("off"):
            assert all(s is not None for graph in gs[1:] for s in graph["src"])
        for j in range(len(gs)):
            prefix = gs[: j + 1]
            v = horizon(e, frame, prefix, z["action"])
            assert 0 <= v["executed"] <= v["strict"] <= v["direct"] <= v["raw"] <= CFG.depth
            v["first_support"] = first_support(e, frame, prefix)
            assert bool(v["strict"]) == (v["first_support"] == "supported")
            out.setdefault("_scales", []).append(dict(case=c, arm=arm, it=it, level=j, **v))
        top.append(v)
        out["iterations"].append(dict(case=c, arm=arm, it=it, **v))
    row = dict(
        case=c,
        arm=arm,
        complete=int(done),
        calls=z["calls"],
        nodes=sum(z["work"][::2]),
        edges=sum(z["work"][1::2]),
        **{
            k: count.get(k, 0)
            for k in (
                "solves",
                "covered",
                "missing",
                "root_extra",
                "other_extra",
                "fit_ns",
                "interp_ns",
            )
        },
        **{
            k: mean(v[k] for v in top) if done else None
            for k in (*DEPTH, "same", "near", "loose")
        },
    )
    out["audit"].append(row)
    return row


def realized(e, frame, gs, records):
    """Match the initial plan to the actual closed loop including later actions and wind."""
    g = gs[-1]
    by = {tuple(g["points"][i]): (i, d, edges) for i, d, edges in g["rows"]}
    n = 0
    s = e.s
    for t, r in enumerate(records, 1):
        if r["stop"]:
            break
        item = by.get(key(frame, gs, s))
        if item is None or t != item[1]:
            break
        i, _, edges = item
        src, a = command(gs, i)
        if (
            a is None
            or src != nearest_vertex(frame.local(s))
            or not np.allclose(a, r["action"], atol=1e-7, rtol=0)
        ):
            break
        s = r["state"]
        dst = key(frame, gs, s)
        if not any(
            w > 0 and y is not None and tuple(y) == dst and event == e.event(s)
            for y, event, w in edges
        ):
            break
        n += 1
    return n


def replay(out, z, mode, tr, diag):
    c, arm = z["case"], z["arm"]
    e = Hover(c)
    rs = z["records"]
    assert z["mode"] == mode and z["limit"] == LIMITS[mode]
    assert 1 <= len(rs) <= e.limit and rs[0]["cpu"] >= z["init"] >= 0
    first = rs[0]
    delivered = not first["stop"]
    if first["stop"] != "cpu":
        assert (
            first["stop"] == tr["stop"]
            and first["calls"] == tr["calls"]
            and first["work"] == tr["work"]
        )
        assert first.get("action") == tr["action"]
        if delivered:
            assert first["paths"] == tr["paths"]
            for k, v in tr["details"].items():
                assert first[k] == v
            assert (
                first["metrics"]["interpolated_points_built"]
                == diag["covered"] + diag["missing"]
            )
    real = 0.0
    if delivered:
        frame = FineFrame(z["used"], z["origin"])
        real = mean(realized(e, frame, gs, rs) for gs in tr["graphs"])
    for i, r in enumerate(rs):
        assert (
            r["cpu"] >= 0
            and 0 <= r["calls"] <= CAP
            and len(r["work"]) == 4
            and min(r["work"]) >= 0
        )
        if r["stop"]:
            assert i == len(rs) - 1 and not e.event(e.s) and "action" not in r
            assert r["stop"] == "cpu" or (r["stop"] == "calls" and r["calls"] == CAP)
            break
        assert r["cpu"] <= LIMITS[mode]
        check_path(r["paths"], arm)
        m = r["metrics"]
        assert m["complete_iterations"] == len(r["paths"])
        assert m["prior_calls"] == sum(map(len, r["paths"]))
        assert m["chain_expanded_nodes"] <= sum(r["work"][::2])
        assert r["calls"] == m["oracle_samples"] + (0 if i else CFG.warmup + len(e.actions))
        assert r["candidates"] in (len(e.actions), len(e.actions) + 1)
        assert r["novel"] == int(not any(np.array_equal(a, r["action"]) for a in e.actions))
        if arm.startswith("off"):
            assert m["interpolated_points_built"] == 0
        if arm.endswith("none"):
            assert r["fits"] == r["novel"] == 0 and r["candidates"] == len(e.actions)
        execute(e, r)
    reason = rs[-1]["stop"]
    assert reason or e.event(e.s) or e.steps == e.limit

    def sums(k):
        return sum(r.get(k, 0) for r in rs)

    def metric(k):
        return sum(r.get("metrics", {}).get(k, 0) for r in rs)

    row = dict(
        case=c,
        arm=arm,
        mode=mode,
        stream=stream(c),
        ok=int(e.steps == e.limit and not e.event(e.s)),
        exit=int(bool(e.event(e.s))),
        cut=int(reason == "calls"),
        timeout=int(reason == "cpu"),
        steps=e.steps,
        attempts=len(rs),
        cpu=sums("cpu"),
        wall=sums("wall"),
        calls=sums("calls"),
        peak=max(r["calls"] for r in rs),
        fits=sums("fits"),
        novel=sums("novel"),
        interpolations=metric("interpolated_points_built"),
        added=metric("coarse_frontier_added"),
        priors=metric("prior_calls"),
        restored=metric("restored_puct_context_hits"),
        iterations=metric("complete_iterations"),
        delivered=int(delivered),
        first_cpu=first["cpu"],
        first_wall=first["wall"],
        first_calls=first["calls"],
        nodes=sum(first["work"][::2]),
        edges=sum(first["work"][1::2]),
        coarse=first["work"][2],
        first_fit=first.get("fits"),
        realized=real,
        **{k: diag[k] if delivered else 0 for k in (*DEPTH, "same")},
    )
    assert sum(row[k] for k in ("ok", "exit", "cut", "timeout")) == 1
    out["episodes"].append(row)
    return row


def verify(out, case, bundle, sources):
    ref = bundle["audit"]["on_all"]
    assert set(bundle) == {"audit", *LIMITS}
    for group in bundle.values():
        assert set(group) == set(ARMS)
        for arm in ARMS:
            check_meta(group[arm], ref, case, arm, sources)
    for arm in ARMS:
        tr = bundle["audit"][arm]
        diag = inspect(out, tr)
        for mode in LIMITS:
            replay(out, bundle[mode][arm], mode, tr, diag)
        crosscheck(bundle["main"][arm], bundle["long"][arm])

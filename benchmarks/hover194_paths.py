"""Measure the first-decision horizon by replay, separate from planner timings."""

from collections import Counter
from statistics import mean

import numpy as np

from benchmarks.hover180_paths import horizon
from benchmarks.hover184_verify import realized
from experiments.hover180 import Hover
from namp.coordinates import FineFrame

STOPS = ("root_anchor", "failure", "dead", "repeat", "outside", "depth")


def stop(g, cap):
    rows = g["rows"]
    if not rows:
        return "root_anchor"
    i, d, edges = rows[-1]
    ((dest, code, weight),) = edges
    assert weight == 1
    if code == -1:
        return "failure"
    if code == 2:
        return "dead"
    assert code == 0 and dest is not None
    if dest in [g["points"][k] for k, _, _ in rows]:
        return "repeat"
    if dest not in g["points"]:
        return "outside"
    assert d == cap
    return "depth"


def check_trace(z, t):
    first = z["records"][0]
    for k in (
        "case",
        "source",
        "core",
        "arm",
        "used",
        "origin",
        "H",
        "h",
        "optimized",
        "blend_rule",
    ):
        assert z[k] == t[k], k
    assert t["stop"] is None
    assert t["action"] == first["action"] and t["calls"] == first["calls"]
    assert t["paths"] == first["paths"] and t["work"] == first["work"]
    assert [v for a, v in t["candidates"]] == first["q"]
    assert t["details"]["decision"] == first["decision"]
    assert [a for a, _ in t["candidates"][:17]] == Hover.actions


def audit_trace(z, t):
    check_trace(z, t)
    first = z["records"][0]
    frame = FineFrame(t["used"], t["origin"])
    env = Hover(z["case"])
    rows = []
    depth = z["core"]["depth"]
    for it, (gs, path, nodes) in enumerate(
        zip(t["graphs"], first["paths"], first["nodes"], strict=True), 1
    ):
        assert [g["exp"] for g in gs] == [[0] * 12, *path]
        assert [len(g["points"]) for g in gs] == nodes
        for j, g in enumerate(gs):
            assert len(g["src"]) == nodes[j] and None not in g["src"]
            if j:
                assert all(0 <= i < nodes[j - 1] for i in g["src"])
            else:
                assert all(len(a) == 4 for a in g["src"])
            assert len({i for i, d, edges in g["rows"]}) == len(g["rows"]) <= nodes[j]
            for k, (i, d, edges) in enumerate(g["rows"], 1):
                assert (
                    0 <= i < nodes[j]
                    and k == d <= depth
                    and len(edges) == 1
                    and edges[0][2] == 1
                )
            sub = gs[: j + 1]
            v = horizon(env, frame, sub, t["action"])
            assert 0 <= v["executed"] <= v["strict"] <= v["direct"] <= v["raw"] <= depth
            assert v["extra"] == 0 and v["raw"] == len(g["rows"])
            reason = stop(g, depth)
            if reason == "root_anchor":
                x = frame.physical(
                    [v * 2**p for v, p in zip(g["points"][g["root"]], g["exp"], strict=True)]
                )
                assert env.region_anchor(x) == -1
            value = realized(env, frame, sub, z["records"])
            assert 0 <= value <= v["raw"]
            rows.append(
                dict(
                    case=z["case"],
                    arm=z["arm"],
                    iteration=it,
                    level=j,
                    top=int(j + 1 == len(gs)),
                    points=nodes[j],
                    reason=reason,
                    realized=value,
                    **{k: v[k] for k in ("raw", "direct", "strict", "same", "executed")},
                )
            )
    fine = [r for r in rows if not r["level"]]
    out = {}
    for prefix, group in [("fine", fine), ("top", [r for r in rows if r["top"]])]:
        for k in ("raw", "direct", "strict", "same", "executed", "realized"):
            out[f"{prefix}_{k}"] = mean(r[k] for r in group)
        out[f"{prefix}_max"] = max(r["strict"] for r in group)
    out["delivered"] = max(r["executed"] for r in rows)
    out["realized_max"] = max(r["realized"] for r in rows)
    out["over12"] = int(out["fine_max"] > 12)
    return rows, out


def by_level(name, arm, rows):
    for j in sorted({r["level"] for r in rows}):
        group = [r for r in rows if r["level"] == j]
        counts = Counter(r["reason"] for r in group)
        assert sum(counts[k] for k in STOPS) == len(group)
        yield dict(
            panel=name,
            arm=arm,
            level=j,
            rounds=len(group),
            **{
                k: float(np.mean([r[k] for r in group]))
                for k in ("points", "raw", "strict", "same", "executed", "realized")
            },
            **{k: counts[k] for k in STOPS},
        )


def long_paths(name, arm, rows):
    """Count cases with a common witness for depth, action and realized prefix."""
    threshold = 12
    fine = [r for r in rows if r["level"] == 0]
    long = [r for r in fine if r["strict"] > threshold]
    aligned = [r for r in long if r["same"]]
    return dict(
        panel=name,
        arm=arm,
        n=len({r["case"] for r in fine}),
        rounds=len(fine),
        raw_max=max(r["raw"] for r in fine),
        raw_at24=sum(r["raw"] == 24 for r in fine),
        raw_over12=sum(r["raw"] > threshold for r in fine),
        strict_over12=len(long),
        strict_cases=len({r["case"] for r in long}),
        same_cases=len({r["case"] for r in aligned}),
        first_edge_cases=len({r["case"] for r in aligned if r["realized"] >= 1}),
        realized_cases=len({r["case"] for r in aligned if r["realized"] > threshold}),
        top_cases=len({r["case"] for r in rows if r["top"] and r["strict"] > threshold}),
    )

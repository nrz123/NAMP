"""独立重放 R182 的动作、预算、格长和图。未交付的图只进诊断表。"""

from statistics import mean

import numpy as np

from benchmarks.hover180 import execute
from benchmarks.hover180_paths import horizon
from experiments.hover180 import CAP, CFG, FINE, Hover
from experiments.hover181 import stream, width
from experiments.hover182 import LIMITS
from namp.coordinates import FineFrame

HORIZONS = ("raw", "direct", "strict", "executed", "near", "loose")


def check_frame(z, reference, c, arm, sources):
    assert (z["case"], z["arm"]) == (c, arm)
    if arm == "cem":
        return
    assert z["source"] == sources[stream(c)]
    for k in ("origin", "h", "H"):
        assert z[k] == reference[k]
    assert np.array_equal(z["used"], width(arm.split("_")[0], z["h"], z["H"]))


def check_path(paths, arm):
    cfg = FINE if arm.endswith("_fine") else CFG
    assert (
        cfg.value_iterations <= len(paths) <= cfg.value_iterations + cfg.root_extra_iterations
    )
    for path in paths:
        x = np.zeros(12, dtype=int)
        for exp in path:
            y = np.asarray(exp)
            assert (
                y.shape == (12,)
                and (x <= y).all()
                and (x < y).any()
                and (y <= cfg.max_exp).all()
            )
            x = y
        assert len(path) < cfg.max_scales
        assert len(path) + 1 == cfg.max_scales or x.min() == cfg.max_exp


def diagnose(out, tr):
    """逐级重放最细至最粗图，不使用闭环未来状态或风扰。"""
    c = tr["case"]
    arm = tr["arm"]
    frame = FineFrame(tr["used"], tr["origin"])
    e = Hover(c)
    w = tr["work"]
    assert tr["paid"] == sum(tr["calls"].values()) + CFG.warmup + len(e.actions) <= CAP
    done = tr["action"] is not None
    if not done:
        assert tr["paid"] == CAP and not tr["levels"]
    else:
        check_path([[g["exp"] for g in gs[1:]] for gs in tr["levels"]], arm)
        assert len(tr["levels"]) == len(tr["initial"])
    top = []
    final = 0
    for it, graphs in enumerate(tr["levels"], 1):
        for j in range(len(graphs)):
            v = horizon(e, frame, graphs[: j + 1], tr["action"])
            assert 0 <= v["executed"] <= v["strict"] <= v["direct"] <= v["raw"] <= CFG.depth
            assert v["points"] == v["fine"] - v["merged"] + v["extra"]
            final += v["expanded"]
            is_top = int(j + 1 == len(graphs))
            out["levels"].append(dict(case=c, arm=arm, it=it, level=j, top=is_top, **v))
            if is_top:
                top.append(v)
    assert final <= w["nodes"]
    assert w["nodes"] == sum(
        w.get(k, 0) for k in ("grow", "coarse", "next", "request", "rebuild", "backup")
    )
    row = dict(
        case=c,
        arm=arm,
        complete=int(done),
        calls=tr["paid"],
        nodes=w["nodes"],
        edges=w["edges"],
        final=final if done else None,
        chains=w["chains"],
        hits=tr["hits"],
        repeated=w["same_product"],
        **{
            k: mean(r[k] for r in top) if top else None
            for k in (*HORIZONS, "same", "merged", "extra", "points")
        },
    )
    out["trace"].append(row)
    return row


def agree(r, tr):
    """有决定时校验动作、图路径和计量，CPU 中断的部分图不对齐。"""
    if r["stop"] == "cpu":
        return
    assert r.get("action") == tr["action"] and r["calls"] == tr["paid"]
    assert sum(r["work"][::2]) == tr["work"]["nodes"]
    assert sum(r["work"][1::2]) == tr["work"]["edges"]
    if not r["stop"]:
        assert r["paths"] == [[g["exp"] for g in gs[1:]] for gs in tr["levels"]]
        assert r["metrics"]["chain_cache_hits"] == tr["hits"]
        assert r["metrics"]["diffusions"] == tr["diffusions"]


def crosscheck(left, right):
    for r, s in zip(left["records"], right["records"]):
        if r["stop"] == "cpu" or s["stop"] == "cpu":
            break
        assert {k: v for k, v in r.items() if k not in ("cpu", "wall")} == {
            k: v for k, v in s.items() if k not in ("cpu", "wall")
        }


def replay(out, z, mode, trace):
    c = z["case"]
    arm = z["arm"]
    e = Hover(c)
    rs = z["records"]
    assert z["mode"] == mode and z["limit"] == LIMITS[mode]
    assert 1 <= len(rs) <= e.limit and rs[0]["cpu"] >= z["init"] >= 0
    first = rs[0]
    stop = rs[-1]["stop"]
    for i, r in enumerate(rs):
        assert r["cpu"] >= 0 and 0 <= r["calls"] <= CAP
        assert len(r["work"]) == 4 and min(r["work"]) >= 0
        if arm.endswith("_fine"):
            assert r["work"][2:] == [0, 0]
        if arm == "cem":
            assert not sum(r["work"])
        if r["stop"]:
            assert not e.event(e.s) and i == len(rs) - 1 and "action" not in r
            assert r["stop"] == "cpu" or (r["stop"] == "calls" and r["calls"] == CAP)
            break
        assert r["cpu"] <= z["limit"]
        if arm != "cem":
            m = r["metrics"]
            check_path(r["paths"], arm)
            assert m["complete_iterations"] == len(r["paths"])
            assert m["prior_calls"] == sum(map(len, r["paths"]))
            assert m["chain_expanded_nodes"] <= sum(r["work"][::2])
            assert r["calls"] == m["oracle_samples"] + (0 if i else CFG.warmup + len(e.actions))
        execute(e, r)
    assert stop or e.steps == e.limit or e.event(e.s)
    delivered = int(not first["stop"])

    def counter(k):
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
        delivered=delivered,
        attempts=len(rs),
        steps=e.steps,
        calls=sum(r["calls"] for r in rs),
        cpu=sum(r["cpu"] for r in rs),
        wall=sum(r["wall"] for r in rs),
        peak=max(r["calls"] for r in rs),
        max_cpu=max(r["cpu"] for r in rs),
        first_calls=first["calls"],
        first_cpu=first["cpu"],
        init=z["init"],
        priors=counter("prior_calls"),
        restored=counter("restored_puct_context_hits"),
        nodes=sum(first["work"][::2]) if trace else None,
        edges=sum(first["work"][1::2]) if trace else None,
        fine_nodes=first["work"][0] if trace else None,
        coarse_nodes=first["work"][2] if trace else None,
        total_nodes=sum(sum(r["work"][::2]) for r in rs) if trace else None,
        total_edges=sum(sum(r["work"][1::2]) for r in rs) if trace else None,
    )
    if trace and delivered:
        assert trace["complete"]
    for k in HORIZONS:
        row[k] = (trace[k] if delivered else 0) if trace else None
    assert sum(row[k] for k in ("ok", "exit", "cut", "timeout")) == 1
    out["episodes"].append(row)
    return row

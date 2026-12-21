"""利用独立首步重放拆分投影、插值、细层补点与实际计算量。"""

from statistics import mean

import numpy as np

from benchmarks.hover180_paths import horizon
from experiments.hover180 import CFG, Hover
from experiments.hover181_trace import STAGES
from namp.coordinates import FineFrame, nearest_vertex, project

AXES = ("x", "y", "z", "rx", "ry", "rz", "vx", "vy", "vz", "wx", "wy", "wz")


def resolution(e, frame):
    outcomes = np.array([e.transition(e.s, a) for a in e.actions])
    pts = [nearest_vertex(frame.local(y)) for y in outcomes]
    error = np.array([frame.physical(p) for p in pts]) - outcomes
    return dict(
        unique=len(set(pts)),
        rmse=float(np.sqrt(np.mean((error / e.scales) ** 2))),
        pos_error=float(np.sqrt(np.mean(np.sum(error[:, :3] ** 2, axis=1)))),
    )


def fixed_cloud(points, path):
    cells = set(map(tuple, points))
    initial = len(cells)
    for lower, upper in zip(path, path[1:]):
        cells = {project(k, lower, upper) for k in cells}
    return initial, len(cells)


def geometry(out, c, base):
    # 固定原精度图的格心及粗化路径，再量化，隔离重新规划后样本变化。
    h, H = np.array(base["h"]), np.array(base["H"])
    for j, k in enumerate(AXES):
        out["axes"].append(dict(case=c, axis=k, h=h[j], H=H[j], factor=H[j] / h[j]))
    origin = base["origin"]
    source = FineFrame(h, origin)
    for it, levels in enumerate(base["levels"], 1):
        cloud = [source.physical(p) for p in levels[0]["points"]]
        path = [g["exp"] for g in levels]
        for arm, w in [("base", h), ("wide", np.minimum(h * 4, H)), ("auto", H)]:
            f = FineFrame(w, origin)
            count, final = fixed_cloud([nearest_vertex(f.local(s)) for s in cloud], path)
            out["fixed"].append(
                dict(case=c, it=it, arm=arm, n=len(cloud), fine=count, coarse=final)
            )


def check_trace(out, ref, tr):
    c = ref["case"]
    arm = ref["arm"]
    tag = dict(case=c, arm=arm)
    for k in ("case", "arm", "source", "h", "H", "used", "origin"):
        assert ref[k] == tr[k]
    r = ref["records"][0]
    assert tr["paid"] == r["calls"] == sum(tr["calls"].values()) + CFG.warmup + 17
    assert tr["action"] == r.get("action")
    w = tr["work"]
    assert 0 <= w["same_product"] <= w["same_law"] <= w["same_point"] <= w["nodes"]
    assert sum(w.get(k, 0) for k in STAGES) == w["nodes"]
    tm = tr["timings"]
    total = sum(tm.values())
    adv = sum(w.get(k + "_ns", 0) for k in STAGES)
    assert 0 < adv <= total
    for stage in STAGES:
        out["phases"].append(
            dict(
                **tag,
                stage=stage,
                nodes=w.get(stage, 0),
                calls=tr["calls"].get(stage, 0),
                ms=tm.get(stage, 0) / 1e6,
                advance_ms=w.get(stage + "_ns", 0) / 1e6,
            )
        )
    for j, b in enumerate(tr["built"]):
        assert 0 < b["direct"] <= b["lower"] and b["inserted"] <= CFG.interp_budget
        assert b["points"] == b["direct"] + b["inserted"]
        out["builds"].append(
            dict(
                **tag,
                index=j,
                it=b["it"],
                phase=b["phase"],
                lower=b["lower"],
                direct=b["direct"],
                inserted=b["inserted"],
                merged=b["lower"] - b["direct"],
                points=b["points"],
                ms=b["ns"] / 1e6,
            )
        )
    e = Hover(c)
    frame = FineFrame(tr["used"], tr["origin"])
    final = 0
    top = []
    if tr["action"] is not None:
        m = r["metrics"]
        assert len(tr["levels"]) == len(tr["initial"]) == m["complete_iterations"]
        assert m["chain_expanded_nodes"] <= w["nodes"]
        assert m["diffusions"] == tr["diffusions"] and m["chain_cache_hits"] == tr["hits"]
        assert m["interpolated_points_built"] == sum(b["inserted"] for b in tr["built"])
        for it, graphs in enumerate(tr["levels"], 1):
            assert [g["exp"] for g in graphs[1:]] == r["paths"][it - 1]
            for j, g in enumerate(graphs):
                v = horizon(e, frame, graphs[: j + 1], tr["action"])
                final += v["expanded"]
                if j:
                    prev = graphs[j - 1]
                    n, direct = fixed_cloud(prev["points"], [prev["exp"], g["exp"]])
                else:
                    n = direct = v["points"]
                inserted = v["points"] - direct
                assert 0 <= inserted <= CFG.interp_budget and v["extra"] >= 0
                initial = tr["initial"][it - 1]
                row = dict(
                    **tag,
                    it=it,
                    level=j,
                    top=int(j + 1 == len(graphs)),
                    initial=initial,
                    added=v["fine"] - initial,
                    local_merge=n - direct,
                    local_insert=inserted,
                    net=initial - v["points"],
                    **v,
                )
                assert row["net"] == v["merged"] - v["extra"] - row["added"]
                out["levels"].append(row)
                if row["top"]:
                    top.append(row)
        assert sum(t["added"] for t in top) == m["coarse_frontier_added"]
        assert final <= w["nodes"]
    metric = (
        "initial",
        "added",
        "fine",
        "merged",
        "extra",
        "points",
        "net",
        "raw",
        "direct",
        "strict",
        "executed",
        "near",
        "loose",
    )
    out["trace"].append(
        dict(
            **tag,
            complete=int(bool(top)),
            calls=tr["paid"],
            nodes=w["nodes"],
            edges=w["edges"],
            final=final if top else None,
            chains=w["chains"],
            hits=tr["hits"],
            diffusions=tr["diffusions"],
            same_point=w["same_point"],
            same_law=w["same_law"],
            same_product=w["same_product"],
            cpu_ms=total / 1e6,
            advance_ms=adv / 1e6,
            rebuild_nodes=w.get("rebuild", 0),
            refine_calls=tr["calls"].get("refine", 0),
            intervening=w.get("coarse", 0) + w.get("rebuild", 0),
            rebuild_ms=tm.get("rebuild", 0) / 1e6,
            refine_ms=tm.get("refine", 0) / 1e6,
            **resolution(e, frame),
            **{k: mean(t[k] for t in top) if top else None for k in metric},
        )
    )

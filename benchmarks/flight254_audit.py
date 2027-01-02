"""Rebuild proposals and verify the moment at which the two allocators diverge."""

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight249_summary as physics
from benchmarks.flight240_summary import action, read
from benchmarks.flight251_checks import inspect as fixed
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight254 import ARMS, NAMP, designs
from namp.adaptive_discovery import arrival_score
from namp.advance_review import as_program, proposal, votes


def check_capacity(env, r, z, g, arm):
    if "advance" not in read(r):
        return fixed(env, r, z, g, arm)
    d, spread = g.geometry(env.s)
    np.testing.assert_allclose([d, spread], [z["distance"], z["spread"]], atol=1.0e-10, rtol=0)
    assert z["limits"] == [1, 2, 1]
    secure = [gap for _, gap, s, m in z["hits"] if gap >= 0.12 and (s >= 1 or m >= 0.35)]
    final = [2, 2, 4] if len(secure) >= 2 and max(secure) < 0.24 else z["limits"]
    assert z["final"] == final
    return physics.verify(
        env, r, z, guidance=g, caps=[(1, 1, 2), (1, 1, 1), (final[0], 1, final[2])]
    )


def verify_extra(env, g, fs, d, r):
    a = d.get("advance")
    if a is None:
        return []
    assert r["arm"] in ("R254", "Geom")
    H = env.limit - env.steps
    z = d["discovery"]
    eligible = [t for t in z["hits"] if t[1] >= 0.12 and (t[2] > 0 or t[3] >= 0.35)]
    parent = max(eligible, key=lambda t: arrival_score(H - t[2], t[1], t[3], H))[0]
    assert parent == a["parent"]
    assert a["mode"] == "tested"
    assert d["access"] and len(a["values"]) <= 2
    for i, lat, v in a["values"]:
        assert i in d["access"][0] and np.isfinite(v)
        assert as_program(fs[i]).lateral[0] == lat
    section = g.section(env.s, H)
    side = section[3] if section else 0.0
    assert abs(side - a["side"]) < 1e-10
    base, guided = votes(as_program(fs[parent]).lateral[0], side, a["values"])
    assert (base, guided) == (a["default"], a["guided"])
    sign = guided if r["arm"] == "R254" else base
    assert sign == a["sign"] and a["index"] == len(fs)
    f = proposal(fs[parent], sign)
    fs.append(f)
    # Independent serial integration, with no simulator handles from planning.
    x = env.s.copy()
    gap = 1.0
    hit = []
    for j in range(H):
        u = f.action(g, x, j)
        x = env.predict_many([x], [u])[0]
        fail = env.event(x) < 0 or np.any(
            np.abs(env.feat(x) - env.feat(env.s)) > physics.RANGES
        )
        if fail:
            break
        gap = min(gap, g.clearance(x))
        if env.event(x) == 1:
            hit = [[len(fs) - 1, gap, H - j - 1, g.margin(x)]]
            break
    assert bool(fail) == a["failed"] and j + 1 - int(fail) == a["steps"]
    assert 0 <= a["calls"] <= j + 1
    assert z["calls"] + a["calls"] <= int(r["repair_calls"])
    np.testing.assert_allclose(hit, a["hits"], atol=1.0e-9, rtol=0)
    if "ready" in d:
        q = d["ready"]
        assert a["selected"] == q["rows"][q["choice"]][0]
    return a["hits"]


def indicators(d):
    a = d.get("advance", {})
    q = d.get("ready", {})
    choices = q.get("rows", [])
    return dict(
        tested=int(a.get("mode") == "tested"),
        two=int(len(a.get("values", [])) == 2),
        changed_sign=int(a.get("default") != a.get("guided")),
        added_calls=a.get("calls", 0),
        extra_hit=int(bool(a.get("hits"))),
        eligible=int(any(x[0] == a.get("index") for x in choices)),
        used=int("selected" in a and a["selected"] == a.get("index")),
        direct=int(q.get("changed", False)),
    )


def checked(job):
    key, seq = job
    cls = dict(designs())[key[0]]
    if key[0].startswith(("low", "high")):
        shift_check(key)
    else:
        scene_check(key, cls)
    rows = {}
    for arm in ARMS:
        alias = "R252" if arm in NAMP else arm
        rows[arm] = dict(
            episode(key, cls, alias, seq[arm], discovery_check=check_capacity), arm=arm
        )
    pairs = [paired.compare(key, a, "R254", seq, rows) for a in ARMS if a != "R254"]
    by_arm = {r["reference"]: r for r in pairs}
    first = []
    for j, group in enumerate(zip(*(seq[a] for a in NAMP))):
        if any(r["cut"] for r in group):
            break
        a, b, c = group
        assert a["full"] == b["full"] == c["full"]
        if not int(a["full"]):
            for r in (b, c):
                paired.same_history(a, r, ("arm",))
            continue
        x, y, z = map(read, group)
        common = []
        detail = {}
        for arm, d in zip(NAMP, (x, y, z), strict=True):
            if "discovery" in d:
                common.append({k: v for k, v in d["discovery"].items() if k != "levels"})
                result = inspect(key, cls, seq[arm], j, d, added=verify_extra)
                detail[arm] = result
            else:
                detail[arm] = {}
        assert not common or len(common) == 3 and common[0] == common[1] == common[2]
        same = ("parent", "values", "side", "default", "guided", "mode")
        assert all(y.get("advance", {}).get(k) == z.get("advance", {}).get(k) for k in same)
        assert x.get("options") == y.get("options") == z.get("options")
        assert y.get("access", [[]])[:1] == z.get("access", [[]])[:1]
        guided = indicators(z)
        if not guided["changed_sign"]:
            assert not by_arm["Geom"]["action_step"] and not by_arm["Geom"]["gain"]
            assert len(seq["Geom"]) == len(seq["R254"])
            for left, right in zip(seq["Geom"][j:], seq["R254"][j:], strict=True):
                paired.same_history(left, right, ("arm",))
        first.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=j + 1,
                **guided,
                **{"Geom_" + k: v for k, v in indicators(y).items()},
                **{
                    arm + "_" + field: rows[arm]["first_" + field]
                    for arm in NAMP
                    for field in ("depth", "span", "goal", "cpu", "calls", "late")
                },
                **{
                    arm + "_graph_ms": d["engine"][0] / 1e6
                    for arm, d in zip(NAMP, (x, y, z), strict=True)
                },
                **{arm + "_distinct": detail[arm].get("distinct", 0) for arm in NAMP},
                **{
                    arm + "_changed": int(action(r) != action(c))
                    for arm, r in zip(NAMP[:2], (a, b), strict=True)
                },
                **{arm + "_diff": by_arm[arm]["action_step"] for arm in NAMP[:2]},
                **{arm + "_gain": by_arm[arm]["gain"] for arm in NAMP[:2]},
            )
        )
        break
    return list(rows.values()), pairs, first

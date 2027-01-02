"""Reconstruct the first choice, including each signed path, with scalar physics."""

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks.flight240_summary import action, read
from benchmarks.flight249_summary import RANGES
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight254_audit import check_capacity, verify_extra
from benchmarks.flight255 import ARMS, NAMP, designs
from scenarios.flight255 import DeadlineFlight


def proposal(env, g, fs, d, r):
    # The R254 proposal ledger stores the selected index before stress testing.
    previous = "Geom" if r["arm"] == "GeoRisk" else "R254"
    return verify_extra(env, g, fs, d, dict(r, arm=previous))


def serial(env, g, policy, wind, seen):
    x = env.s.copy()
    gap = 1.0
    origin = env.feat(x).copy()
    for t, w in enumerate(wind):
        u = policy.action(g, x, t)
        seen.add((t, x.tobytes(), u))
        x = env.predict_many([x], [u])[0]
        x[6:9] += w
        gap = min(gap, g.clearance(x))
        event = env.event(x)
        if np.any(np.abs(env.feat(x) - origin) > RANGES):
            event = -1
        if event:
            break
    return [int(event), len(wind) - 1 - t, float(gap)]


def rerank(env, g, fs, d, r, hits, controls, scores, winner):
    z = d.get("stress_pair")
    if r["arm"] not in ("GeoRisk", "R255") or "advance" not in d:
        assert z is None
        return winner
    assert z["initial"] == winner
    ids = [row[0] for row in d["ready"]["rows"]]
    others = [i for i, u in enumerate(controls) if u != controls[winner]]
    reason = "unopposed"
    if others:
        rival = max(others, key=lambda i: (ids[i] == d["advance"]["index"], scores[i]))
        if scores[winner] - scores[rival] <= 0.16:
            pair = [winner, rival]
            room = all(hits[ids[i]][0] >= 0.32 and hits[ids[i]][1] >= 3 for i in pair)
            reason = "margin" if room else "tested"
    assert reason == z["reason"]
    if reason != "tested":
        assert not z["tests"] and z["calls"] == 0 and z["chosen"] == winner
        return winner
    left = env.limit - env.steps
    winds = DeadlineFlight.stresses(g, env.s, left)
    np.testing.assert_allclose(winds.mean(axis=0), g.means(left), atol=1.0e-12)
    unique = set()
    assert [v[0] for v in z["tests"]] == pair
    for i, tests in z["tests"]:
        assert len(tests) == 2
        for wind, logged in zip(winds, tests, strict=True):
            actual = serial(env, g, fs[ids[i]], wind, unique)
            np.testing.assert_allclose(actual, logged, rtol=0, atol=1e-9)
            event, slack, gap = actual
            scores[i] += (
                0.16 + 0.02 * min(2, slack) + 0.03 * min(1, gap / 0.3)
                if event > 0
                else -0.06
                if event < 0
                else 0.0
            ) / 2
    assert z["calls"] == len(unique) <= 4 * left
    assert z["calls"] + d["advance"]["calls"] + d["discovery"]["calls"] <= int(
        r["repair_calls"]
    )
    assert z["chosen"] == max(pair, key=scores.__getitem__)
    return z["chosen"]


def indicators(d):
    z = d.get("stress_pair", {})
    q = d.get("ready", {})
    a = d.get("advance", {})
    pairs = z.get("tests", [])
    chosen = z.get("chosen", q.get("choice"))
    pick = q["rows"][chosen][0] if chosen is not None else -1
    out = dict(
        reason=z.get("reason", "absent"),
        stress_calls=z.get("calls", 0),
        reranked=int(z.get("chosen") != z.get("initial")),
        extra_hit=int(bool(a.get("hits"))),
        extra_used=int(pick == a.get("index")),
        preselected=int(a.get("selected", -1) == a.get("index")),
        alternatives=int(len(q.get("rows", [])) >= 2),
    )
    hits = {
        i: (gap, slack)
        for i, gap, slack, _ in d.get("discovery", {}).get("hits", []) + a.get("hits", [])
    }
    for side in (0, 1):
        info = pairs[side][1] if pairs else []
        k = q["rows"][pairs[side][0]][0] if pairs else None
        out.update(
            {
                f"{name}_{side}": v if info else ""
                for name, v in (
                    ("hits", sum(x[0] > 0 for x in info)),
                    ("slack", sum(x[1] for x in info if x[0] > 0)),
                    ("fail", sum(x[0] < 0 for x in info)),
                    ("late", sum(x[0] == 0 for x in info)),
                    ("nominal", hits[k][1] if info else None),
                )
            }
        )
    return out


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
    pairs = [paired.compare(key, a, "R255", seq, rows) for a in ARMS if a != "R255"]
    by_arm = {r["reference"]: r for r in pairs}
    pairs.append(paired.compare(key, "R254", "Budget", seq, rows))
    first = []
    for j, group in enumerate(zip(*(seq[a] for a in NAMP))):
        if any(r["cut"] for r in group):
            break
        assert len({r["full"] for r in group}) == 1
        if not int(group[0]["full"]):
            for r in group[1:]:
                paired.same_history(group[0], r, ("arm",))
            continue
        data = {r["arm"]: read(r) for r in group}
        common = []
        for arm, d in data.items():
            if "discovery" in d:
                common.append({k: v for k, v in d["discovery"].items() if k != "levels"})
                inspect(key, cls, seq[arm], j, d, added=proposal, rerank=rerank)
        assert not common or len(common) == len(NAMP) and all(z == common[0] for z in common)
        x, y, z = data["Budget"], data["GeoRisk"], data["R255"]
        for k in ("ready", "options", "advance", "access"):
            assert x.get(k) == z.get(k)
        assert all(
            y.get("advance", {}).get(k) == z.get("advance", {}).get(k)
            for k in ("parent", "values", "side", "guided", "default")
        )
        direction = int(
            z.get("advance", {}).get("guided") != z.get("advance", {}).get("default")
        )
        if not direction:
            assert not by_arm["GeoRisk"]["action_step"]
        assert rows["R255"]["first_calls"] - rows["Budget"]["first_calls"] == z.get(
            "stress_pair", {}
        ).get("calls", 0)
        assert bool(indicators(z)["reranked"]) == bool(by_arm["Budget"]["action_step"])
        first.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=j + 1,
                steered=direction,
                **indicators(z),
                **{"GeoRisk_" + k: v for k, v in indicators(y).items()},
                **{
                    arm + "_" + field: rows[arm]["first_" + field]
                    for arm in NAMP
                    for field in ("depth", "span", "goal", "cpu", "calls", "late")
                },
                **{arm + "_graph_ms": d["engine"][0] / 1e6 for arm, d in data.items()},
                **{
                    r["arm"] + "_changed": int(action(r) != action(group[-1]))
                    for r in group[:-1]
                },
                **{arm + "_diff": by_arm[arm]["action_step"] for arm in NAMP[:-1]},
                **{arm + "_gain": by_arm[arm]["gain"] for arm in NAMP[:-1]},
            )
        )
        break
    return list(rows.values()), pairs, first

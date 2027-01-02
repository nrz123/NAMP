"""Reconstruct the first choice, including each signed path, with scalar physics."""

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks.flight240_summary import action, read
from benchmarks.flight249_summary import RANGES
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight254_audit import check_capacity
from benchmarks.flight255_audit import proposal
from benchmarks.flight255_audit import rerank as prior
from benchmarks.flight256 import ARMS, NAMP, designs
from namp.horizon import continuations
from scenarios.flight255 import DeadlineFlight

EXTRA = [("R254", "Budget"), ("Budget", "R255"), ("Budget", "Hold"), ("R255", "Hold")]


def evaluate(env, g, x, tail, wind, seen):
    gap = min(1.0, g.clearance(x))
    origin = env.feat(env.s)
    event = steps = 0
    for t, w in enumerate(wind[: tail.remaining]):
        u = tail.action(g, x, t)
        seen.add((t, x.tobytes(), u))
        x = env.predict_many([x], [u])[0]
        x[6:9] += w
        steps = t + 1
        gap = min(gap, g.clearance(x))
        event = env.event(x)
        if np.any(np.abs(env.feat(x) - origin) > RANGES):
            event = -1
        if event:
            break
    return [int(event), len(wind) - steps, float(gap)]


def score(path):
    event, slack, gap = path
    if event <= 0:
        return -0.06 if event else 0.0
    return 0.16 + 0.02 * min(2, slack) + 0.03 * min(1, gap / 0.3)


def rerank(env, g, fs, d, r, hits, controls, scores, winner):
    z = d.get("successor")
    if r["arm"] not in ("Hold", "R256") or "advance" not in d:
        assert z is None
        return prior(env, g, fs, d, r, hits, controls, scores, winner)
    assert z["initial"] == winner
    ids = [row[0] for row in d["ready"]["rows"]]
    others = [i for i, u in enumerate(controls) if u != controls[winner]]
    reason = "unopposed"
    if others:
        rival = max(others, key=lambda i: (ids[i] == d["advance"]["index"], scores[i]))
        if scores[winner] - scores[rival] <= 0.16:
            gap, slack, _ = hits[ids[winner]]
            reason = "tested" if gap < 0.24 or slack <= 1 else "margin"
    left = env.limit - env.steps
    starts = []
    if reason == "tested":
        pair = [winner, rival]
        winds = DeadlineFlight.stresses(g, env.s, left)
        for i in pair:
            for wind in winds:
                x = env.predict_many([env.s.copy()], [controls[i]])[0]
                x[6:9] += wind[0]
                if env.event(x) or np.any(np.abs(env.feat(x) - env.feat(env.s)) > RANGES):
                    reason = "terminal"
                starts.append(x)
    assert reason == z["mode"]
    if reason != "tested":
        assert not z["branches"] and z["calls"] == z["extra"] == 0 and z["chosen"] == winner
        return winner
    assert pair == z["pair"]
    tails = [fs[ids[i]].advance() for i in pair]
    seen = set()
    own = [
        evaluate(env, g, x, tails[i // 2], winds[i % 2, 1:], seen) for i, x in enumerate(starts)
    ]
    assert len(seen) == z["calls"]
    base = [
        scores[k] + sum(score(p) / 2 for p in own[2 * j : 2 * j + 2])
        for j, k in enumerate(pair)
    ]
    held = int(base[1] > base[0])
    assert held == z["held"]
    upper = base[1 - held] + sum(
        (0.22 - score(x)) / 2 for i, x in enumerate(own) if x[0] <= 0 and i // 2 != held
    )
    mode = (
        "held"
        if r["arm"] == "Hold"
        else (
            "compared"
            if any(p[0] <= 0 for p in own) and upper >= base[held] - 1e-12
            else "settled"
        )
    )
    assert z["backup"] == mode
    seen.clear()
    bonus = [0.0, 0.0]
    for i, (before, (stored, alts)) in enumerate(zip(own, z["branches"], strict=True)):
        np.testing.assert_allclose(before, stored, atol=1.0e-9, rtol=0.0)
        j = i // 2
        value = score(before)
        plans = []
        if mode == "compared" and before[0] <= 0:
            local = next(continuations(g, starts[i], left - 1, None))
            plans = [f for f in dict.fromkeys((tails[1 - j], local)) if f != tails[j]]
        for plan, logged in zip(plans, alts, strict=True):
            path = evaluate(env, g, starts[i], plan, winds[i % 2, 1:], seen)
            np.testing.assert_allclose(path, logged, atol=1.0e-9, rtol=0.0)
            value = max(value, score(path) - 0.01)
        bonus[j] += value / 2
    assert len(seen) == z["extra"]
    np.testing.assert_allclose(bonus, z["bonus"], atol=1.0e-9, rtol=0.0)
    assert z["chosen"] == pair[int(scores[rival] + bonus[1] > scores[winner] + bonus[0])]
    return z["chosen"]


def moved(log):
    return int(log.get("chosen") != log.get("initial"))


def indicators(data):
    d = data["R256"]
    z = d.get("successor", {})
    b = z.get("branches", [])
    q = d.get("ready", {})
    a = d.get("advance", {})
    i = z.get("chosen", q.get("choice"))
    pick = q["rows"][i][0] if i is not None else -1
    old = data["R255"].get("stress_pair", {})
    h = data["Hold"].get("successor", {})
    assert h.get("mode") == z.get("mode")
    assert [r[0] for r in b] == [r[0] for r in h.get("branches", [])]
    return dict(
        reason=z.get("mode", "absent"),
        backup=z.get("backup", "none"),
        stress_calls=z.get("calls", 0),
        extra=z.get("extra", 0),
        reranked=moved(z),
        old_switch=moved(old),
        held_switch=moved(h),
        reversed=int(moved(h) != moved(z)),
        failures=sum(own[0] <= 0 for own, _ in b),
        recovered=sum(any(t[0] > 0 for t in alts) for _, alts in b),
        direct=int(q.get("changed", False)),
        steered=int(a.get("guided") != a.get("default")),
        extra_used=int(pick == a.get("index")),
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
    pairs = [paired.compare(key, a, "R256", seq, rows) for a in ARMS if a != "R256"]
    by_arm = {r["reference"]: r for r in pairs}
    pairs.extend(paired.compare(key, a, b, seq, rows) for a, b in EXTRA)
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
        x = data["Budget"]
        info = indicators(data)
        for arm, field in (
            ("R255", "old_switch"),
            ("Hold", "held_switch"),
            ("R256", "reranked"),
        ):
            d = data[arm]
            for k in ("ready", "options", "advance", "access"):
                assert x.get(k) == d.get(k)
            check = d.get("successor", d.get("stress_pair", {}))
            assert rows[arm]["first_calls"] - rows["Budget"]["first_calls"] == check.get(
                "calls", 0
            ) + check.get("extra", 0)
            assert info[field] == int(action(seq[arm][j]) != action(seq["Budget"][j]))
        assert info["reversed"] == int(action(seq["Hold"][j]) != action(seq["R256"][j]))
        first.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=j + 1,
                **info,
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

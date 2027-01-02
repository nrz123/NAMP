"""Rebuild conditional value forecasts, decisions, disturbances and final outcomes."""

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight258_audit as prev
from benchmarks.flight240_summary import action, read
from benchmarks.flight249_summary import RANGES
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight259 import ARMS, NAMP, designs
from namp.route_risk import SelectiveBudget
from scenarios.flight259 import outcome

EXTRA = [("Pace", "Route"), ("Pace", "R258"), ("R256", "Pace"), ("R256", "R258")]
NEW = ("Route", "R259")


def capacity(env, r, z, g, arm):
    if r["arm"] in NEW:
        r = dict(r, arm="Pace")
    return prev.capacity(env, r, z, g, arm)


def rank(env, g, fs, d, r, *args):
    if r["arm"] in NEW:
        r = dict(r, arm="R256")
    return prev.rank(env, g, fs, d, r, *args)


def recompute(env, g, fs, d, aided):
    if "route" not in d:
        return aided
    z = d["route"]
    paths = {}
    H = env.limit - env.steps

    def check(i, offset, duration, expected):
        if i not in paths:
            states = [env.s.copy()]
            for t in range(H):
                x = states[-1]
                y = env.predict_many([x], [fs[i].action(g, x, t)])[0]
                states.append(y)
                e = int(env.event(y))
                if np.any(np.abs(env.feat(y) - env.feat(env.s)) > RANGES):
                    e = -1
                if e:
                    break
            paths[i] = (states, e)
        states, e = paths[i]
        assert len(states) - 1 - offset == duration
        computed = outcome(g, states[offset], states[offset + 1 :], H - offset, e)
        np.testing.assert_allclose(computed, expected, rtol=0, atol=1.0e-10)

    for i, n, h, u, v, c, loss, gain, changes in z["prefix"]:
        assert i in d["access"][0]
        check(i, n, h, [u, v, c])
        discount = 0.97**h
        np.testing.assert_allclose(
            [loss, gain],
            [-discount * (0.8 * v + 0.2 * (1 - c)), discount * 0.8 * u],
            atol=1e-10,
            rtol=0,
        )
        for before, after in changes:
            assert abs(2 * after - before - loss - gain) < 1e-10
    for j, (r, t) in enumerate(zip(d["ready"]["rows"], z["root"], strict=True)):
        i, h, u, v, c, bonus = t
        assert i == r[0] and abs(bonus - (0.18 * (u - v) + 0.05 * (c - 1))) < 1.0e-10
        check(i, 0, h, [u, v, c])
        aided[j] += bonus
    return aided


def signals(data):
    a, b = data["Pace"], data["Route"]
    x, y = a.get("advance", {}), b.get("advance", {})
    details = b.get("route", {})
    q = b.get("ready", {})
    pre = [v + 0.035 * f + 0.07 * c for _, v, f, c in q.get("rows", [])]
    targets = details.get("prefix", [])
    return dict(
        prefix_count=len(targets),
        writes=sum(len(row[-1]) for row in targets),
        change=sum(abs(q - p) for row in targets for p, q in row[-1]),
        scored=len(details.get("root", [])),
        lead_changed=int(bool(pre) and int(np.argmax(pre)) != q["choice"]),
        direction=int(x.get("sign") != y.get("sign")),
        extended=int(bool(b.get("corridor", {}).get("paths"))),
        alternative=int(bool(y.get("hits"))),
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
            episode(
                key,
                cls,
                alias,
                seq[arm],
                discovery_check=capacity,
                allocation=SelectiveBudget(True, 8000)
                if arm == "R259"
                else prev.budget("Pace" if arm == "Route" else arm),
            ),
            arm=arm,
        )
    pairs = [paired.compare(key, a, "R259", seq, rows) for a in ARMS if a != "R259"]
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
                inspect(
                    key, cls, seq[arm], j, d, added=prev.segments, rerank=rank, adjust=recompute
                )
        assert not common or len(common) == len(NAMP) and all(z == common[0] for z in common)
        paired.same_history(seq["Route"][j], seq["R259"][j], ("arm",))
        info = signals(data)
        info["route_action"] = int(action(seq["Pace"][j]) != action(seq["Route"][j]))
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

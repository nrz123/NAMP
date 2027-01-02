"""Audit the long graph against continuous paths and replay each paired decision."""

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks.flight240_summary import action, read
from benchmarks.flight249_summary import RANGES, verify
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight254_audit import check_capacity as old_capacity
from benchmarks.flight255_audit import proposal
from benchmarks.flight256_audit import rerank
from benchmarks.flight258 import ARMS, NAMP, designs
from namp.distant_review import Allocation
from namp.guarded_review import GuardedBudget, RollingBudget

EXTRA = [("R257", "Pace"), ("Pace", "Trust"), ("R256", "Pace"), ("R256", "R257")]
NEW = ("Pace", "Trust", "R258", "R257")


def budget(arm):
    if arm == "R256":
        return None
    cls = {"R257": Allocation, "R258": GuardedBudget}.get(arm, RollingBudget)
    return cls(True, 8000)


def capacity(env, r, z, g, arm):
    d = read(r)
    if "corridor" not in d:
        return old_capacity(env, r, z, g, arm)
    info = d["corridor"]
    assert z["limits"] == [1, 2, 1] and not info["tight"]
    assert info["enabled"] == (r["arm"] in NEW)
    assert g.geometry(env.s) == (z["distance"], z["spread"]) or np.allclose(
        g.geometry(env.s), [z["distance"], z["spread"]]
    )
    assert len(z["levels"]) == 3
    if info["enabled"]:
        assert z["levels"][0] == [info["size"]]
        assert info["size"] <= 3 + len(info["paths"])
    else:
        assert not info["paths"]
    return verify(
        env, r, z, guidance=g, caps=[(1, 1, 8 if info["enabled"] else 2), (1, 0, 1), (1, 0, 1)]
    )


def segments(env, g, fs, d, r):
    # Rebuild each nominal path from the physical root without the rollout cache.
    z = d.get("corridor", {})
    ends = {i: n for i, n, _ in d["options"]}
    calls = {}
    for i, a, b, length in z.get("paths", []):
        assert i in d["access"][0] and a == ends[i] and b >= a + 2
        ends[i] = b
        if i not in calls:
            calls[i] = [env.s.copy()]
        states = calls[i]
        while len(states) <= b:
            x = states[-1]
            u = fs[i].action(g, x, len(states) - 1)
            y = env.predict_many([x], [u])[0]
            assert not env.event(y)
            assert np.all(np.abs(env.feat(y) - env.feat(env.s)) <= RANGES)
            states.append(y)
        displacement = np.linalg.norm(states[b][:2] - states[a][:2])
        assert displacement >= 0.18 and abs(displacement - length) < 1e-8
    assert len(calls) <= 2 and len(z.get("paths", [])) <= 6
    checked = set()
    bill = 0
    for i, a, b, cost, outcomes in z.get("checks", []):
        assert r["arm"] in ("Trust", "R258")
        assert i in d["access"][0] and i not in checked
        assert b >= a + 2 and b <= env.limit - env.steps and len(outcomes) == 2
        checked.add(i)
        x = env.s.copy()
        for t in range(a):
            x = env.predict_many([x], [fs[i].action(g, x, t)])[0]
            assert not env.event(x)
        swaps = set()
        for w, record in zip(g.paired_wind(x, b - a, False), outcomes, strict=True):
            state = x.copy()
            for step in range(a, b):
                u = fs[i].action(g, state, step)
                swaps.add((step, state.tobytes(), u))
                state = env.predict_many([state], [u])[0]
                state[6:9] += w[step - a]
                event = int(env.event(state))
                if np.any(np.abs(env.feat(state) - env.feat(env.s)) > RANGES):
                    event = 2
                if event:
                    break
            assert record[:2] == [event, step - a + 1]
            assert record[2] in (0, 1) and not (event and record[2])
            np.testing.assert_allclose(env.feat(state), record[3], rtol=0, atol=1.1e-9)
        assert cost == len(swaps) <= 2 * (b - a) - 1
        bill += cost
    advance = d.get("advance", {})
    evidence = d.get("successor", {})
    assert bill + advance.get("calls", 0) + evidence.get("calls", 0) + evidence.get(
        "extra", 0
    ) + d["discovery"]["calls"] <= int(r["repair_calls"])
    return proposal(env, g, fs, d, r)


def rank(env, g, fs, d, r, *args):
    # Keep the original initial successor comparison across all NAMP arms.
    return rerank(env, g, fs, d, dict(r, arm="R256") if r["arm"] in NEW else r, *args)


def indicators(data):
    pace, trust = data["Pace"], data["Trust"]
    assert pace.get("options") == trust.get("options")
    a, b = pace.get("advance", {}), trust.get("advance", {})
    links = trust.get("corridor", {}).get("paths", [])
    return dict(
        probes=len(trust.get("corridor", {}).get("checks", [])),
        changed_law=sum(
            any(not v[2] for v in x[-1]) for x in trust.get("corridor", {}).get("checks", [])
        ),
        segment_calls=sum(x[3] for x in trust.get("corridor", {}).get("checks", [])),
        extended=int(bool(links)),
        segments=len(links),
        future=max((t for _, _, t, _ in links), default=0),
        direction=int(a.get("sign") != b.get("sign")),
        new_hit=int(bool(b.get("hits"))),
        plain_hit=int(bool(a.get("hits"))),
        direct=int(trust.get("ready", {}).get("changed", False)),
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
                allocation=budget(arm),
            ),
            arm=arm,
        )
    pairs = [paired.compare(key, a, "R258", seq, rows) for a in ARMS if a != "R258"]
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
                inspect(key, cls, seq[arm], j, d, added=segments, rerank=rank)
        assert not common or len(common) == len(NAMP) and all(z == common[0] for z in common)
        paired.same_history(seq["Trust"][j], seq["R258"][j], ("arm",))
        info = indicators(data)
        info["segment_action"] = int(action(seq["Pace"][j]) != action(seq["Trust"][j]))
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

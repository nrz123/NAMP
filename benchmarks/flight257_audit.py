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
from benchmarks.flight257 import ARMS, NAMP, designs
from namp.distant_review import Allocation

EXTRA = [("R256", "Lean"), ("Lean", "Span"), ("R256", "Span"), ("R255", "R256")]
NEW = ("Lean", "Span", "R257")


def capacity(env, r, z, g, arm):
    d = read(r)
    if "corridor" not in d:
        return old_capacity(env, r, z, g, arm)
    info = d["corridor"]
    assert z["limits"] == [1, 2, 1] and not info["tight"]
    assert info["enabled"] == (r["arm"] in ("Span", "R257"))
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
    return proposal(env, g, fs, d, r)


def rank(env, g, fs, d, r, *args):
    # Both follow-up variants retain R256's verified initial pair comparison.
    return rerank(env, g, fs, d, dict(r, arm="R256") if r["arm"] in NEW else r, *args)


def indicators(data):
    lean, span = data["Lean"], data["Span"]
    assert lean.get("options") == span.get("options")
    a, b = lean.get("advance", {}), span.get("advance", {})
    links = span.get("corridor", {}).get("paths", [])
    return dict(
        extended=int(bool(links)),
        segments=len(links),
        future=max((t for _, _, t, _ in links), default=0),
        direction=int(a.get("sign") != b.get("sign")),
        new_hit=int(bool(b.get("hits"))),
        plain_hit=int(bool(a.get("hits"))),
        direct=int(span.get("ready", {}).get("changed", False)),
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
                allocation=Allocation(arm == "R257", 8000) if arm in NEW else None,
            ),
            arm=arm,
        )
    pairs = [paired.compare(key, a, "R257", seq, rows) for a in ARMS if a != "R257"]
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
        paired.same_history(seq["Span"][j], seq["R257"][j], ("arm",))
        info = indicators(data)
        info["long_action"] = int(action(seq["Lean"][j]) != action(seq["Span"][j]))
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

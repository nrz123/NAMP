"""Audit projected geometry, selected laws, and physical first exits separately."""

from collections import Counter

import numpy as np

from benchmarks.flight198_motion import cell
from namp.coordinates import project


def ordinary(p):
    seq = [tuple(p["root"])]
    for y, ev, *_ in p["modal"]:
        if ev or y is None:
            break
        seq.append(tuple(y))
    return seq


def compress(seq):
    """Compress only consecutive duplicate full-state cells. Retain the exit clock."""
    steps = []
    last = seq[0]
    for i, y in enumerate(seq[1:], 1):
        if last != y:
            steps.append((i, y))
            last = y
    return steps


def projected(a, b, axis):
    assert a["exp"] == b["exp"][:-1]
    lo, hi = a["exp"][-1], b["exp"][-1]
    points = [project(y, lo, hi) for y in ordinary(a)]
    assert points[0] == tuple(b["root"])
    exits = compress(points)
    n = len(points) - 1
    same = sum(x[axis] == y[axis] for x, y in zip(points, points[1:]))
    assert len(exits) <= n and n - len(exits) <= same
    jumps = ordinary(b)[1:]
    k = clock = 0
    for (t, dst), y in zip(exits, jumps):
        if dst != y:
            break
        k += 1
        clock = t
    first = b["modal"][0] if b["modal"] else None
    pattern = int(n >= 2 and points[0] == points[1] != points[2])
    match = int(
        bool(pattern and first and first[0] is not None and tuple(first[0]) == points[2])
    )
    change = np.subtract(hi, lo)
    return dict(
        pairs=1,
        uniform=int(np.all(change == 1)),
        axis2=int(change[axis] == 1),
        lower=n,
        same_axis=same,
        same_xyz=sum(x[:3] == y[:3] for x, y in zip(points, points[1:])),
        loops=n - len(exits),
        exits=len(exits),
        prefix_jumps=k,
        prefix_lower=clock,
        aac=pattern,
        blocked_aac=pattern * int(b["root_code"] == -1),
        match=match,
        live_match=match * int(first[1] == 0 if first else 0),
        all_stop_projection=int(n > 0 and not exits),
        first_extended=int(bool(exits and exits[0][0] > 1)),
        beyond_projection=int(len(jumps) > len(exits) and n > 0),
        jump_count=len(jumps),
    )


def trace(e, frame, p):
    """Two clocks on one trajectory. Hold the modal donor's command until first exit.
    Strict stops counting once a delayed exit occurs. No dwell is credited on mismatch.
    """
    s = e.s.copy()
    x = cell(frame, p["exp"], s)
    assert x == tuple(p["root"])
    clock = one = matches = 0
    result = Counter()
    for y, code, _, a, borrowed in p["modal"]:
        if y is None or code not in (-1, 0, 1) or clock == e.limit:
            break
        kind = "borrowed" if borrowed else "direct"
        result[kind + "_tested"] += 1
        start = clock
        while clock < e.limit:
            s = np.asarray(e.transition(s, a))
            s[6:9] += e.wind[clock]
            clock += 1
            dst = cell(frame, p["exp"], s)
            event = e.event(s)
            if dst != x or event:
                break
        if dst != tuple(y) or event != code:
            break
        x = dst
        h = clock - start
        matches += 1
        one += int(h == 1 and one == matches - 1)
        result[kind + "_matched"] += 1
        result["delayed"] += int(h > 1)
        result["equivalent"] = clock
        if event:
            break
    result["strict_steps"] = one
    result["matched_edges"] = matches
    assert 0 <= one <= matches <= result["equivalent"] <= e.limit
    return result


def progress(e, frame, p):
    """Goal-directed spatial predictions, excluding failure and nonspatial outcomes."""
    bounds = 1 << np.array(p["exp"][-1])
    dist = prior = e.distance
    borrowed = steps = 0
    for y, ev, _, _, inf in p["modal"]:
        if y is None or ev not in (0, 1):
            break
        steps += 1
        borrowed += int(inf)
        dist = min(dist, np.linalg.norm(e.goal - frame.physical(y * bounds)[:3]))
        if not borrowed:
            prior = dist
        if ev:
            break
    return dict(
        advance=e.distance - dist,
        spatial=steps,
        borrow_steps=borrowed,
        extends=int(prior - dist > 1e-9),
        borrow_gain=prior - dist,
        uses=int(borrowed > 0),
    )


def audit_level(e, frame, a, b, cache, protect=False):
    axis = int(np.argmax(np.abs(e.goal)))
    info = projected(a, b, axis)
    center = frame.physical((1 << np.array(b["exp"][-1])) * b["root"])
    assert e.event(e.s) == 0
    code = e.event(center)
    assert b["root_code"] == (0 if protect and code == -1 else code)
    if b["root_code"]:
        assert not b["modal"]
    info.update(
        center_neg=int(code == -1),
        blocked=int(b["root_code"] == -1),
        positive_root=int(code == 1),
        tilt=int(np.linalg.norm(center[3:5]) >= 0.75),
        yaw=int(abs(center[5]) >= 1),
        blocked_tilt_only=int(
            code == -1 and np.linalg.norm(center[3:5]) >= 0.75 and abs(center[5]) < 1
        ),
        nonroot_goal=int(bool(b["goal"])),
        would_block_aac=info["aac"] * int(code == -1),
    )
    # A regional root stop is entered in paths with no outgoing transition.
    if not b["root_code"]:
        info.update(b.get("stats", {}))
    info.update(describe(e, frame, b, cache))
    return info


def describe(e, frame, p, cache):
    key = (
        tuple(map(tuple, p["exp"])),
        tuple(
            (tuple(y) if y is not None else None, ev, tuple(a), borrow)
            for y, ev, _, a, borrow in p["modal"]
        ),
    )
    if key not in cache:
        cache[key] = dict(**trace(e, frame, p), **progress(e, frame, p))
    return cache[key]


def inspect(e, frame, f, cache):
    """Same initial state, all complete value iterations and adjacent scale pairs."""
    first = f["log"][0]
    assert len(f["initial"]) == len(first["paths"])
    fine = []
    upper = []
    totals = Counter()
    twice = Counter()
    for i, levels in enumerate(f["initial"]):
        assert len(levels) == 1 + len(first["paths"][i])
        for j, p in enumerate(levels):
            assert p["exp"][1:] == first["paths"][i][:j]
            mass, anchor, *_ = first["contacts"][i][j]
            assert mass == p["positive"] and anchor == (p["root_code"] == 1)
            assert tuple(p["root"]) == cell(frame, p["exp"], e.s)
            if j == 0:
                fine.append(describe(e, frame, p, cache))
                continue
            info = audit_level(e, frame, levels[j - 1], p, cache, "root" in f["arm"])
            if "mask" in f["arm"]:
                assert not info.get("stop_alt", 0)
            if "plain" in f["arm"]:
                assert not info.get("inferred", 0) and not info["uses"]
            upper.append(info)
            totals.update(info)
            if info["uniform"]:
                twice.update(info)
    out = {}
    for key, metric in (
        ("one", "strict_steps"),
        ("span", "equivalent"),
        ("reach", "advance"),
        ("depth", "spatial"),
    ):
        vals = [x.get(metric, 0) for x in fine]
        others = [x.get(metric, 0) for x in upper]
        out["fine_" + key] = max(vals)
        out["upper_" + key] = max(others, default=0)
        out["best_" + key] = max(vals + others)
        out["longer_" + key] = int(max(vals + others) > max(vals) + 1e-9)
        out["first_fine_" + key] = vals[0]
        out["first_best_" + key] = max([vals[0], *others[: len(f["initial"][0]) - 1]])
    return out, totals, twice


def witness_pair(e, frame, a, b):
    """Only for the fixed 2x first scale. Do the two actual commands visit A,A,C?"""
    seq = ordinary(a)
    A = tuple(b["root"])
    C = project(seq[2], a["exp"][-1], b["exp"][-1])
    assert project(seq[1], a["exp"][-1], b["exp"][-1]) == A != C
    center = frame.physical((1 << np.array(b["exp"][-1])) * C)
    result = dict(
        target_failure=int(e.event(center) == -1),
        target_tilt=int(np.linalg.norm(center[3:5]) >= 0.75),
    )
    for wind, tag in [(False, "still"), (True, "wind")]:
        s = e.s.copy()
        ok = True
        for i, dest in enumerate((A, C)):
            s = np.asarray(e.transition(s, a["modal"][i][3]))
            if wind:
                s[6:9] += e.wind[i]
            ok = ok and cell(frame, b["exp"], s) == dest
            if e.event(s):
                break
        result[tag + "_safe"] = int(e.event(s) == 0)
        result[tag + "_at_C"] = int(not e.event(s) and cell(frame, b["exp"], s) == C)
        result[tag + "_aac"] = int(ok and not e.event(s))
    return result


def fixed_record(e, frame, a, b, cache, arm):
    z = audit_level(e, frame, a, b, cache, "root" in arm)
    first = b["modal"][0] if b["modal"] else None
    if z["aac"]:
        z.update(witness_pair(e, frame, a, b))
        z["stopped_aac"] = int(bool(first and first[1] == 2))
        z["matched_failure"] = int(z["match"] and first[1] == -1)
        if z["matched_failure"]:
            assert z["target_failure"]
            z["failure_safe"] = z["wind_safe"]
            z["failure_at_C"] = z["wind_at_C"]
            z["failure_aac"] = z["wind_aac"]
            z["failure_still"] = z["still_aac"]
    z["opened"] = int(z["center_neg"] and z["spatial"] > 0)
    z["rescued_match"] = z["match"] * z["center_neg"]
    z["rescued_live"] = z["live_match"] * z["center_neg"]
    return z

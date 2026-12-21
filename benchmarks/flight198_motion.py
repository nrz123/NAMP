"""Measure residence, held-command first exits and goal-path replays outside planning."""

from collections import Counter

import numpy as np

from namp.coordinates import FineFrame, nearest_vertex, project
from scenarios.flight197 import DISTANCES, Flight


def cell(frame, exps, s):
    # Sequential rounded projections matter, and differ from one final rounding.
    x = nearest_vertex(frame.local(s))
    for lo, hi in zip(exps, exps[1:]):
        x = project(x, lo, hi)
    return x


def dwell(points):
    """Count complete runs, keeping right censoring separate at the flight end."""
    out = Counter()
    src = points[0]
    start = 0
    for t, dst in enumerate(points[1:], 1):
        if dst != src:
            out[t - start] += 1
            src = dst
            start = t
    return out, len(points) - 1 - start


def geometry(frame, exps, states):
    """Same continuous flight under every chart. Errors in original fine-grid units."""
    xyz = np.array(states)
    pts = np.array([cell(frame, exps, s) for s in xyz], dtype=int)
    width = 1 << np.array(exps[-1])
    increments = np.diff(pts, axis=0) * width
    error = np.abs(increments - np.diff(xyz, axis=0) / np.array(frame.h))
    return pts, error


def along(env, frame, path, *, wind):
    """Follow a modal command only from a physically matched prefix.

    If it stays in the source cell, hold it up to first exit, terminal or timeout.
    This is a separate measurement, never a new planner transition.
    """
    s = env.s.copy()
    exps = path["exp"]
    x = cell(frame, exps, s)
    assert x == tuple(path["root"])
    stats = Counter()
    for t, (y, code, _, action, borrowed) in enumerate(path["modal"]):
        if y is None or code not in (-1, 0, 1):
            stats["stopped"] += 1
            break
        assert t < env.limit and x == cell(frame, exps, s)
        prefix = "borrowed" if borrowed else "direct"
        bin_id = 0 if t < 3 else 1 if t < 6 else 2 if t < 10 else 3
        stats[prefix + str(bin_id)] += 1
        stats[prefix] += 1
        stats["edges"] += 1
        h = 0
        while t + h < env.limit:
            s = np.asarray(env.transition(s, action))
            if wind:
                s[6:9] += env.wind[t + h]
            h += 1
            observed = cell(frame, exps, s)
            event = env.event(s)
            if h == 1:
                if observed == tuple(y):
                    stats["grid_one"] += 1
                    if event != code:
                        stats["terminal_conflict"] += 1
                if observed == x and not event:
                    stats["same_one"] += 1
            if observed != x or event:
                break
        if observed == tuple(y) and event == code:
            stats["k" + str(h)] += 1
            if h > 1:
                stats["delayed"] += 1
                break
            stats["one"] += 1
            stats[prefix + "_one"] += 1
            stats[prefix + str(bin_id) + "_one"] += 1
        else:
            stats["unresolved" if observed == x and not event else "other"] += 1
            break
        if event:
            break
        x = observed
    assert (
        stats["one"] + stats["delayed"] + stats["unresolved"] + stats["other"] == stats["edges"]
    )
    return stats


def replay_goal(e, start, t, frame, path, wind):
    """Do not switch to a different predicted goal or branch after seeing reality."""
    weight, edges = path["goal"]
    assert abs(weight - np.prod([row[2] for row in edges])) < 1.0e-10
    assert edges[-1][1] == 1 and all(r[1] == 0 for r in edges[:-1])
    assert tuple(path["root"]) == cell(frame, path["exp"], start)
    s = start.copy()
    match = 0
    first = None
    distances = []
    for j, (y, code, _, a, borrow) in enumerate(edges[: e.limit - t]):
        assert y is not None
        s = np.asarray(e.transition(s, a))
        if wind:
            s[6:9] += e.wind[t + j]
        event = e.event(s)
        distances.append(np.linalg.norm(e.goal - s[:3]))
        if borrow and first is None:
            first = j + 1
        if match == j and cell(frame, path["exp"], s) == tuple(y) and event == code:
            match += 1
        if event:
            break
    return dict(
        steps=len(distances),
        event=event,
        match=match,
        exact=match == len(edges),
        first_borrow=first if first is not None else "",
        miss=distances[-1],
        min_distance=min(distances),
    )


def verify_goals(c, k, arm, states, frame, records):
    e = Flight(c, DISTANCES[k])
    for r in records:
        t = r["step"]
        start = states[t]
        path = r["path"]
        prob, edges = path["goal"]
        assert not path["root_code"] and not e.event(start)
        goal = frame.physical(np.array(edges[-1][0]) * (1 << np.array(path["exp"][-1])))
        assert e.event(goal) == 1
        row = dict(
            seed=c,
            distance=DISTANCES[k],
            arm=arm,
            step=t + 1,
            iteration=r["iteration"] + 1,
            scale=r["level"],
            depth=len(edges),
            within=t + len(edges) <= e.limit,
            weight=prob,
            borrowed=sum(int(x[-1]) for x in edges),
            initial_gap=np.linalg.norm(start[:3] - e.goal),
        )
        for mode in ("nominal", "wind"):
            out = replay_goal(e, start, t, frame, path, mode == "wind")
            row.update({mode + "_" + s: v for s, v in out.items()})
        yield row


def physical(c, k, episode):
    e = Flight(c, DISTANCES[k])
    states = [e.s.copy()]
    for a in episode:
        assert not e.event(e.s) and e.steps < e.limit
        states.append(e.step(a).copy())
    assert e.event(e.s) or e.steps == e.limit
    return e, np.asarray(states)


def paired_axis(c, k, flights, paths, axes):
    # Hold the R197 parent trajectory fixed to isolate geometric distortion.
    f = flights["parent"]
    frame = FineFrame(*f["frame"])
    env, states = physical(c, k, [r["action"] for r in f["log"]])
    audit = Flight(c, DISTANCES[k])
    assert np.array_equal(states[0], audit.s)
    baseline = paths["parent"]["paths"][0]
    _, old = geometry(frame, baseline["exp"], states)
    for arm, info in sorted(paths.items()):
        trial = flights[arm]
        assert info["action"] == trial["log"][0]["action"] and info["q"] == trial["first"]["q"]
        for level, p in enumerate(info["paths"]):
            if arm != "parent" and level != 1:
                continue
            assert p["exp"][1:] == trial["first"]["path"][:level]
            assert p["positive"] == trial["first"]["contacts"][0][level][0]
            key = "level" + str(level) if arm == "parent" else axes[int(arm[4:])]
            points, err = geometry(frame, p["exp"], states)
            side = Counter()
            center = frame.physical(np.array(p["root"]) * (1 << np.array(p["exp"][-1])))
            assert audit.event(center) == p["root_code"]
            side["root_failure"] = int(p["root_code"] == -1)
            side["root_xy"] = int(np.linalg.norm(center[:2]) >= audit.boundary_radius)
            side["root_z"] = int(abs(center[2]) >= 1)
            side["root_tilt"] = int(np.linalg.norm(center[3:5]) >= 0.75)
            side["root_yaw"] = int(abs(center[5]) >= 1)
            side["shift"] = float(np.linalg.norm(center[:3] - states[0, :3]))
            for group, w in (("cell", points), ("xyz", points[:, :3])):
                times, censored = dwell(list(map(tuple, w)))
                side[group + "_censored"] = censored
                for n, v in times.items():
                    side[group + str(n)] = v
            if arm != "parent":
                j = int(arm[4:])
                fm = np.abs(np.diff(states[:, j])) / frame.h[j]
                assert np.allclose(np.delete(old, j, axis=1), np.delete(err, j, axis=1))
                moved = fm >= 0.5
                side["mobile"] = int(moved.sum())
                side["hidden"] = int((moved & (np.diff(points[:, j]) == 0)).sum())
                side["axis_steps"] = len(moved)
                side["abs_error"] = float(err[:, j].sum())
                side["fine_error"] = float(old[:, j].sum())
                own_times, residual = dwell(list(points[:, j]))
                side["scalar_censored"] = residual
                for n, v in own_times.items():
                    side["scalar" + str(n)] = v
            for wind in (False, True):
                motion = along(audit, frame, p, wind=wind)
                yield dict(
                    seed=c,
                    k=k,
                    key=key,
                    wind=wind,
                    root=p["root_code"],
                    positive=p["positive"] > 0,
                    extrapolated=bool(p["goal"] and any(row[-1] for row in p["goal"][1])),
                    success=trial["event"] == 1,
                    raw=len(p["modal"]),
                    counts=motion,
                    side=side,
                )

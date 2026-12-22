"""State-by-state MuJoCo replay, trajectory-level reachability and fixed-policy rescues."""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight201_cases import horizons
from benchmarks.flight202_cases import audit
from experiments.flight197_run import flags
from experiments.flight203_feasible import feedback, witness
from experiments.flight203_run import mode
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from scenarios.flight203 import Flight


def feasible(c, task):
    out = {}
    for discrete, kind in enumerate(("continuous", "discrete")):
        path = witness(c, task, discrete)
        e = Flight(c, task)
        for a, state in path["path"]:
            assert not e.event(e.s) and e.steps < e.limit and np.max(abs(a)) <= 1
            if discrete:
                assert np.any(np.all(e.actions == a, axis=1))
            assert np.array_equal(e.step(a), state)
        assert (e.event(e.s) or e.steps == e.limit) and path["event"] == e.event(e.s)
        out[kind] = int(path["event"] == 1)
        out[kind + "_steps"] = e.steps
    return dict(seed=c, task=task, **out)


def rescue(e, states, t):
    """Keep terminal results if already stopped, otherwise run feedback from step t."""
    t = min(t, len(states) - 1)
    b = Flight(e.seed, e.task)
    b.s = states[t].copy()
    b.steps = t
    while not b.event(b.s) and b.steps < b.limit:
        b.step(feedback(b))
    return int(b.event(b.s) == 1)


def geometry(env, frame, data):
    """Existence of a positive lattice center and closest modal approach at t=0."""
    nearest = [[], []]
    modal = [[env.distance], [env.distance]]
    axis = int(np.argmax(np.abs(env.goal)))
    spread = []
    for levels in data["initial"]:
        for j, path in enumerate(levels):
            width = 1 << np.asarray(path["exp"][-1])
            ideal = np.r_[env.goal, np.zeros(9)]
            candidate = frame.physical(width * np.rint(frame.local(ideal) / width))
            # A 0.45m hit is strictly inside the 5m horizontal and 1m vertical bounds.
            # Nearest xyz minimizes distance. Nearest rotation minimizes tilt and |yaw|.
            nearest[int(j > 0)].append(int(env.event(candidate) == 1))
            if j:
                spread.append(int(width[axis] > 1))
            for point, *_ in path["modal"]:
                if point is None:
                    break
                xyz = frame.physical(width * point)[:3]
                modal[int(j > 0)].append(np.linalg.norm(env.goal - xyz))
    return dict(
        fine_exists=max(nearest[0]),
        upper_exists=max(nearest[1], default=0),
        axis_expanded=max(spread, default=0),
        fine_closest=min(modal[0]),
        upper_closest=min(modal[1]),
        upper_nearer=int(min(modal[1]) + 1e-9 < min(modal[0])),
    )


def verify(c, task, arm, data, base, digest):
    assert (c, task, arm, digest) == (
        data["seed"],
        data["task"],
        data["arm"],
        data["checkpoint"],
    )
    assert data["frame"] == base["frame"] and data["initial"][0][0] == base["initial"][0][0]
    costs(*data["cost"])
    e = Flight(c, task)
    log = data["log"]
    first = log[0]
    assert data["cost"][0] == first["calls"]
    assert first["hits"][0][0] == base["log"][0]["hits"][0][0]
    if arm != "pre":
        n = len(data["initial"][0])
        assert data["initial"][0] == base["initial"][0][:n]
    frame = FineFrame(*data["frame"])
    horizon = horizons(e, frame, data)
    horizon.update(geometry(e, frame, data))
    counts = Counter()
    states = [e.s.copy()]
    for r in log:
        assert not e.event(e.s) and e.steps < e.limit and np.max(np.abs(r["action"])) <= 1
        costs(r["calls"], r["cpu"])
        assert r["calls"] >= 17 * r["sources"] + (57 if e.steps == 0 else 0)
        assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
        counts.update(audit(r, mode(arm)))
        counts.update(flags(r))
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
        states.append(e.s.copy())
    assert (e.event(e.s) or e.steps == e.limit) and e.event(e.s) == data["event"]

    def first_at(key):
        return next((i + 1 for i, r in enumerate(log) if flags(r)[key]), 0)

    fine = first_at("fine")
    strict = first_at("strict")
    row = dict(
        seed=c,
        group=stream(c),
        task=task,
        distance=e.distance,
        arm=arm,
        steps=e.steps,
        success=int(data["event"] == 1),
        unsafe=int(data["event"] == -1),
        timeout=int(data["event"] == 0),
        hit_fine_step=fine,
        hit_strict_step=strict,
        miss=int(not fine),
        initial_miss=int(not flags(first)["fine"]),
        initial_strict=int(flags(first)["strict"]),
        lead=int(strict > 0 and (not fine or strict < fine)),
        later_fine=int(0 < strict < fine),
        first_positive_q=int(max(first["q"]) > 0),
        first_zero_q=int(max(first["q"]) == 0),
        progress4=e.distance - np.linalg.norm(e.goal - states[min(4, e.steps)][:3]),
        min_gap=min(np.linalg.norm(e.goal - s[:3]) for s in states),
        **{f"rescue{j}": rescue(e, states, j) for j in (2, 4, 6, 8, 12)},
        **{
            key: counts[key]
            for key in (
                "passes",
                "expansions",
                "nodes",
                "fine",
                "coarse",
                "extra",
                "strict",
                "stops",
            )
        },
        calls=sum(r["calls"] for r in log),
        cpu=sum(r["cpu"] for r in log),
        max_calls=max(r["calls"] for r in log),
        max_cpu=max(r["cpu"] for r in log),
        **horizon,
    )
    return row, states

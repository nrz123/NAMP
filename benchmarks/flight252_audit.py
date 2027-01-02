"""Audit closed-loop events, reconstruct conditional branches, and check route retention."""

import json
from collections import Counter

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight250_summary as old
from benchmarks import flight251_checks as checks
from benchmarks.flight233_replay import replay
from benchmarks.flight237_replay import check_pair
from benchmarks.flight240_summary import action, read
from benchmarks.flight248_support import decode, repeat
from benchmarks.flight249_summary import RANGES
from benchmarks.flight252 import NAMP, designs
from benchmarks.flight252_serial import GROUP
from namp.horizon import search
from scenarios.flight252 import HorizonFlight

FIELDS = """
full first_cpu first_calls first_late first_span first_depth first_goal
later_cpu later_calls graph_ns fine_goal coarse_goal promoted reordered
slots retained clear screen_calls repair_calls face_calls fine_calls
forecasts drifted checks enhanced forecast_calls accepted restored
stress switches probes misses backup_hits reserve_calls
""".split()


def scene_check(key, cls):
    name, s, t = key
    if not name.startswith("calm"):
        old.check_scenario(key, cls)
        return
    envs = dict(designs())
    a = cls(s, t)
    b = envs["gust" + name[-2:]](s, t)
    for k in ("s", "goal", "centers"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert not np.any(a.wind)
    if name.endswith("-1"):
        check_pair(cls, envs["calm+1"], s, t)


def investigate(env, g, z, prior, r, totals, *, allocation=None):
    # Rebuild all mean rollouts and signed stress branches from the true pre-action state.
    origin = env.feat(env.s).copy()
    assert abs(z["bias"]) <= 1.0
    before = env.calls
    winner, rebuilt = search(
        env,
        g,
        prior,
        z["bias"],
        allocation=allocation,
        contains=lambda x: not np.any(np.abs(x - origin) > RANGES),
    )
    assert env.calls - before == z["calls"] <= int(r["screen_calls"])
    assert rebuilt == z, (rebuilt, z)
    totals.update(
        forecasts=1,
        drifted=int(g.rho > 0),
        checks=z["checks"],
        enhanced=z["extra"],
        forecast_calls=z["calls"],
    )
    if winner is None:
        assert not z["hits"]
        return None
    assert list(winner.first) == action(r)
    assert r["proposed"] == r["screen_hits"] == "1" and r["full"] == "0"
    assert int(r["screen_calls"]) == z["calls"]
    tail = winner.policy.advance()
    assert (tail.tolist() if tail and not int(r["event"]) else None) == (
        json.loads(r["policy"]) if r["policy"] else None
    )
    totals.update(accepted=1, restored=int(prior is not None and not z["prior_hit"]))
    w = z["pressure"]
    if w:
        misses = sum(y != 1 for y in w["events"])
        available = sum(v > 0 for v in w["reserves"])
        assert 0 <= available <= misses
        totals.update(
            stress=1,
            switches=int(z["changed"]),
            probes=len(w["events"]),
            misses=misses,
            backup_hits=available,
            reserve_calls=w["calls"],
        )
    return winner


def planning(key, cls, a, seq, *, discovery_check=checks.inspect, allocation=None):
    env = cls(*key[1:])
    env.ceiling = 100000
    g = HorizonFlight(env)
    totals = Counter()
    prior = expected = None
    forecasts = {}
    for i, r in enumerate(seq):
        if r["cut"]:
            break
        d = read(r)
        g.observe(env.s, expected)
        assert abs(g.rho - d["rho"]) < 1e-10
        expected = env.predict_many([env.s.copy()], [action(r)])[0]
        if i:
            totals.update(slots=1)
            if prior:
                forecasts[i] = (env.s.copy(), prior)
        charged = (
            "screen_calls",
            "repair_calls",
            "face_calls",
            "fine_calls",
            "review_calls",
            "continuous_calls",
        )
        assert int(r["calls"]) == 57 * (not i) + sum(int(r[k]) for k in charged)
        totals.update({k: int(r[k]) for k in charged})
        if "forecast" in d:
            assert a == "R252" and totals["full"] and env.limit - i >= 2
            win = investigate(env, g, d["forecast"], prior, r, totals, allocation=allocation)
            if win is not None:
                np.testing.assert_allclose(win.nominal, expected, rtol=0, atol=1e-12)
        if int(r["full"]):
            assert int(r["iterations"]) >= 3
            if "discovery" in d:
                discovery_check(env, r, d["discovery"], g, "R251")
            if not totals["full"]:
                totals.update(
                    first_cpu=float(r["cpu"]),
                    first_calls=int(r["calls"]),
                    first_late=int(float(r["cpu"]) > 0.15),
                    first_span=d["span"],
                    first_depth=int(r["coarse05"]),
                    first_goal=int(r["coarse_goal"]),
                )
            else:
                totals.update(later_cpu=float(r["cpu"]), later_calls=int(r["calls"]))
            totals.update(
                full=1,
                graph_ns=d["engine"][0],
                fine_goal=int(r["fine_goal"]),
                coarse_goal=int(r["coarse_goal"]),
            )
            if a == "R252":
                totals.update(promoted=d["spatial"][0], reordered=d["spatial"][1])
        env.step(action(r))
        prior = decode(json.loads(r["policy"])) if r["policy"] else None
    # Score the inherited route from the disturbed state with zero future kicks.
    outcomes = repeat(env, g, forecasts)
    for event, _, gap, _ in outcomes.values():
        totals.update(retained=int(event > 0), clear=int(event > 0 and gap >= 0.12))
    return {k: totals[k] for k in FIELDS}


def episode(key, cls, a, seq, *, discovery_check=checks.inspect, allocation=None):
    outcome, error = replay(cls, *key[1:], a, seq)
    detail = {k: "" for k in FIELDS}
    if a in NAMP:
        detail = planning(
            key, cls, a, seq, discovery_check=discovery_check, allocation=allocation
        )
    else:
        width = int(a[1:]) * (2 if a[0] == "D" else 1)
        for i, r in enumerate(seq):
            assert not r["full"] and not r["audit"]
            assert 0 < int(r["calls"]) <= width * (16 - i)
    cpu = [float(r["cpu"]) for r in seq]
    calls = [int(r["calls"]) for r in seq]
    return dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        arm=a,
        outcome=outcome,
        error=round(float(error), 10),
        executed=sum(not r["cut"] for r in seq),
        calls=sum(calls),
        cpu=round(sum(cpu), 8),
        over150ms=sum(v > 0.15 for v in cpu),
        max_calls=max(calls),
        max_cpu=max(cpu),
        **detail,
    )


def checked(job):
    key, seq = job
    cls = dict(designs())[key[0]]
    scene_check(key, cls)
    rows = {a: episode(key, cls, a, seq[a]) for a in GROUP}
    pairs = [paired.compare(key, a, "R252", seq, rows) for a in GROUP if a != "R252"]
    first = []
    for a, b in zip(seq["R251"], seq["R252"]):
        if a["cut"] or b["cut"]:
            break
        assert a["full"] == b["full"]
        if not int(a["full"]):
            paired.same_history(a, b, ("arm",))
            continue
        x, y = read(a), read(b)
        for u in (x, y):
            if "discovery" in u:
                u["discovery"].pop("levels")
        assert x.get("discovery") == y.get("discovery")
        first.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=a["step"],
                changed=int(action(a) != action(b)),
                diff_step=pairs[0]["action_step"],
                gain=pairs[0]["gain"],
                promoted=y["spatial"][0],
                reordered=y["spatial"][1],
                **{
                    arm + "_" + field: r["first_" + field]
                    for arm, r in rows.items()
                    if arm in NAMP
                    for field in ("depth", "span", "goal", "cpu", "calls", "late")
                },
            )
        )
        break
    return list(rows.values()), pairs, first

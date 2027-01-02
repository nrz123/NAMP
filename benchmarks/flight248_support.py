"""Offline retained-policy evaluation from actual disturbed states, independent of screen depth."""

import json
from collections import Counter

import numpy as np

from benchmarks.flight240_summary import action, read
from namp.adaptive_routes import Curve
from namp.deadline import Departure
from namp.rolling_recovery import Program, merit, programs, rank, winner
from namp.route_feedback import Feedback
from scenarios.flight248 import PassageFlight

FIELDS = (
    "carry_slots",
    "carried",
    "still_reaches",
    "still_clear",
    "rolls",
    "roll_calls",
    "roll_checks",
    "roll_stress",
    "accepted",
    "secure",
    "prior_missing",
    "prior_replaced",
    "restored",
    "new_action",
    "adjustable",
    "biased",
    "bias_wins",
    "fallback",
    "checked_hits",
    "stress_changed",
)


def decode(a):
    if a[0] == "program":
        return Program(tuple(a[2]), a[1])
    return {3: Feedback, 4: Curve, 6: Departure}[len(a)](*a)


def repeat(env, g, forecasts):
    """Batch all requested starts in one episode; no later wind is added."""
    if not forecasts:
        return {}
    live = list(forecasts)
    states = {k: x for k, (x, f) in forecasts.items()}
    minima = {k: 1.0 for k in live}
    results = {}
    for i in range(env.limit):
        actions = [forecasts[k][1].action(g, states[k], i) for k in live]
        states.update(
            zip(live, env.predict_many([states[k] for k in live], actions), strict=True)
        )
        keep = []
        for k in live:
            x = states[k]
            y = env.event(x)
            minima[k] = min(minima[k], g.clearance(x))
            if y or i + 1 == forecasts[k][1].remaining:
                results[k] = [int(y), i + 1, minima[k], g.margin(x)]
            else:
                keep.append(k)
        live = keep
        if not live:
            break
    assert set(forecasts) == set(results)
    return results


def validate(z, r, env, g, prior, forecasts, counts, *, score=merit, review=None):
    left = env.limit - env.steps
    np.testing.assert_allclose(z["section"], g.section(env.s, left), rtol=0, atol=1.0e-10)
    assert 0.085 <= z["scale"] <= 0.255 and abs(z["bias"]) <= 1.0 and z["age"] >= 0
    assert z["age"] < 4 or z["bias"] == 0.0
    assert 0 <= z["stress"] <= z["calls"] <= int(r["screen_calls"])
    assert z["calls"] <= (24 if review else 14) * left and z["prior"] == (prior is not None)
    variants = list(programs(left, z["section"][3], z["bias"]))
    if review:
        review.extend(z, variants, prior, left)
    options = [] if prior is None else [prior]
    if not z["secure"]:
        options.extend(variants)
    assert len(set(options)) == z["count"] <= 1 + len(variants)
    rows, ids, draws = z["rows"], z["ids"], z["draws"]
    assert (-1 in z["sources"]) == z["held"]
    assert len(set(z["sources"])) == len(rows) <= z["count"]
    for i, (line, src) in enumerate(zip(rows, z["sources"], strict=True)):
        value, n, gap, m, u = line
        assert -1 <= src < len(variants) and 1 <= n <= left and 0 <= m <= 1
        assert abs(score(n, gap, m, left) - value) < 1.0e-11
        f = prior if src == -1 else variants[src]
        assert list(f.action(g, env.s)) == u
        forecasts[env.steps, i] = (env.s.copy(), f)
    assert rank(rows) == ids
    if z["secure"]:
        assert z["held"] and len(rows) == 1 and z["sources"] == [-1]
        assert rows[0][2] >= min(0.38, 0.21 + 0.7 * z["scale"] * z["section"][1])
        assert rows[0][1] < left or rows[0][3] >= 0.3
    if review:
        expected, j = review.choice(z, env, g, forecasts)
    else:
        expected = bool(ids and not z["secure"] and rows[ids[0]][2] < 0.22 and left >= 3)
        assert (draws is not None) == expected
        if expected:
            assert len(draws) == len(ids) and 0 <= z["stress"] <= len(ids) * 2 * (left - 1)
            for y, gaps in draws:
                assert (
                    len(y) == len(gaps) == 2
                    and set(y) <= {-1, 0, 1}
                    and np.isfinite(gaps).all()
                )
        else:
            assert z["stress"] == 0
        j = winner(rows, ids, draws)
    assert j == z["chosen"]
    counts.update(
        rolls=1,
        roll_calls=z["calls"],
        roll_checks=int(expected),
        roll_stress=z["stress"],
        secure=int(z["secure"]),
        fallback=int(j < 0),
        checked_hits=len(rows),
        prior_missing=int(prior is None),
        biased=int(not z["secure"] and z["bias"] != 0.0),
    )
    if j < 0:
        assert "policy" not in z and not int(r["prefix"])
        return
    src = z["sources"][j]
    f = prior if src == -1 else variants[src]
    assert f.tolist() == z["policy"] and rows[j][4] == action(r)
    assert r["proposed"] == r["screen_hits"] == "1" and not int(r["full"])
    assert z["calls"] == int(r["screen_calls"])
    assert (f.advance().tolist() if not int(r["event"]) and f.advance() else None) == (
        json.loads(r["policy"]) if r["policy"] else None
    )
    counts.update(
        accepted=1,
        prior_replaced=int(prior is not None and src != -1),
        restored=int(prior is not None and not z["held"]),
        new_action=int(prior is not None and list(prior.action(g, env.s)) != action(r)),
        adjustable=int(src >= 7),
        bias_wins=int(src >= 7 and z["bias"] != 0.0),
        stress_changed=int(j != ids[0]),
    )


def support(
    key, cls, arm, rows, *, score=merit, expected_arm="R248", guidance=None, review=None
):
    """Missing stored feedback counts as unavailable. Fixed open-loop suffixes are distinct."""
    env = cls(key[1], key[2])
    env.ceiling = 8000
    g = guidance(env) if guidance else PassageFlight(env)
    expected = None
    totals = Counter()
    prior = None
    forecasts = {}
    discovered = False
    for i, r in enumerate(rows):
        if r["cut"]:
            break
        if guidance:
            g.observe(env.s, expected)
            expected = env.predict_many([env.s.copy()], [action(r)])[0]
            assert abs(g.rho - read(r)["rho"]) < 1e-10
        if i:
            totals.update(carry_slots=1)
            if prior is not None:
                assert prior.remaining <= env.limit - i
                forecasts[i, -1] = (env.s.copy(), prior)
                totals.update(carried=1)
        z = read(r).get("roll")
        if z:
            assert arm == expected_arm and discovered
            validate(z, r, env, g, prior, forecasts, totals, score=score, review=review)
        discovered |= bool(int(r["full"]))
        env.step(action(r))
        prior = decode(json.loads(r["policy"])) if r["policy"] else None
    outcomes = repeat(env, g, forecasts)
    for (i, j), (event, n, gap, m) in outcomes.items():
        if j == -1:
            totals.update(
                still_reaches=int(event > 0), still_clear=int(event > 0 and gap >= 0.12)
            )
        else:
            assert event == 1
            np.testing.assert_allclose(
                [n, gap, m], read(rows[i])["roll"]["rows"][j][1:4], rtol=0, atol=1.0e-9
            )
    assert (
        totals["still_clear"]
        <= totals["still_reaches"]
        <= totals["carried"]
        <= totals["carry_slots"]
    )
    return {k: totals[k] for k in FIELDS}

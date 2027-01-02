"""Recompute R251 trigger, candidate IDs, forecasts and costs from physical controls."""

import numpy as np

from benchmarks import flight249_summary as old
from namp.reserve import alternatives, choose, trigger


def inspect(env, row, z, g, arm):
    assert arm == "R251"
    d, spread = g.geometry(env.s)
    np.testing.assert_allclose([d, spread], [z["distance"], z["spread"]], atol=1e-10, rtol=0)
    base = z["limits"]
    secure = [gap for _, gap, s, m in z["hits"] if gap >= 0.12 and (s >= 1 or m >= 0.35)]
    final = [2, base[1], 4] if base and len(secure) >= 2 and max(secure) < 0.24 else base
    assert z["final"] == final
    caps = [base, base] + [final] * (int(row["iterations"]) - 2)
    return old.verify(env, row, z, guidance=g, caps=caps)


def extend(z, variants, prior, left):
    gap = [r[2] for i, r in zip(z["sources"], z["rows"], strict=True) if i < 9]
    expected = left >= 3 and not z["secure"] and (len(gap) < 2 or max(gap) < 0.18)
    assert ("extra" in z) == expected
    if expected:
        pool = alternatives(left, z["section"][3], z["bias"])
        extra = [f for f in dict.fromkeys(pool) if f not in variants and f != prior]
        assert len(extra) == z["extra"] <= 6
        variants.extend(extra)


def replay(env, g, first, f, winds, draws):
    # Rebuild the first endpoint independently. Starting a backup from its own
    # preferred action would give the wrong probability of recovering.
    origin = env.predict_many([env.s.copy()], [first])[0]
    calls = 0
    for j, w in enumerate(winds):
        x = origin.copy()
        x[6:9] += w[0]
        gap = g.clearance(x)
        for i in range(1, f.remaining):
            if env.event(x):
                break
            u = f.action(g, x, i)
            x = env.predict_many([x], [u])[0]
            x[6:9] += w[i]
            gap = min(gap, g.clearance(x))
            calls += 1
        assert env.event(x) == draws[0][j]
        assert abs(gap - draws[1][j]) < 1e-9
    return calls


def choice(z, env, g, forecasts):
    rows, ids, draws, backups = z["rows"], z["ids"], z["draws"], z["backup"]
    left = env.limit - env.steps
    reason = trigger(rows, ids, z["secure"], left)
    assert reason == z["reason"]
    assert bool(reason) == (draws is not None)
    assert (backups is not None) == bool(
        draws and len(ids) == 2 and any(min(y) < 1 for y, _ in draws)
    )
    used = 0
    if draws:
        assert len(draws) == len(ids)
        wind = g.paired_wind(env.s, left, reason == "deadline")
        for j, i in enumerate(ids):
            first = rows[i][4]
            used += replay(env, g, first, forecasts[env.steps, i][1], wind, draws[j])
            if backups:
                used += replay(
                    env, g, first, forecasts[env.steps, ids[1 - j]][1], wind, backups[j]
                )
    assert z["stress"] == used
    return bool(reason), choose(rows, ids, draws, backups)

"""Reconstruct the physical root options and the direct contribution to selection."""

import json

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks.flight237_replay import check_pair
from benchmarks.flight240_summary import action, read
from benchmarks.flight249_summary import RANGES
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight252_shift import OPENING, RHO
from benchmarks.flight253 import ARMS, NAMP, designs
from experiments.flight203 import Limited
from namp.adaptive_discovery import arrival_score
from namp.deadline import guarded_recovery
from namp.rolling_recovery import programs
from scenarios.flight252 import HorizonFlight


def shift_check(key):
    name, s, t = key
    course = dict(designs())
    cls = course[name]
    if name.endswith("-1"):
        check_pair(cls, course[name[:-2] + "+1"], s, t)
    env, plain = cls(s, t), Limited(s, t)
    np.testing.assert_array_equal(env.s, plain.s)
    np.testing.assert_array_equal(env.goal, plain.goal)
    rho = RHO[name[:-2]]
    np.testing.assert_array_equal(env.wind[0], 3 * plain.wind[0])
    np.testing.assert_allclose(
        env.wind[1:] - rho * env.wind[:-1],
        3 * np.sqrt(1 - rho * rho) * plain.wind[1:],
        rtol=0,
        atol=1.0e-14,
    )
    d, lo, hi = OPENING
    axis = env.goal[:2] / np.linalg.norm(env.goal[:2])
    np.testing.assert_allclose(env.centers @ axis, d, atol=1.0e-12)
    cross = env.centers @ np.array([-axis[1], axis[0]]) * int(name[-2:])
    np.testing.assert_allclose(
        [cross[0] + env.post_radius, cross[10] - env.post_radius], [lo, hi], atol=1.0e-12
    )


def inspect(key, cls, seq, j, d, *, added=None, rerank=None, adjust=None):
    env = cls(*key[1:])
    env.ceiling = 100000
    g = HorizonFlight(env)
    g.observe(env.s, None)
    for r in seq[:j]:
        # A delayed first search has observed residuals before discovery.
        expected = env.predict_many([env.s.copy()], [action(r)])[0]
        env.step(action(r))
        g.observe(env.s, expected)
    assert abs(g.rho - d["rho"]) < 1e-10
    z = d["discovery"]
    left = env.limit - env.steps
    fs = list(dict.fromkeys(guarded_recovery(left, (-1, 1))))
    if z["extra"]:
        fs += list(dict.fromkeys(programs(left, g.section(env.s, left)[3], 0.0)))
    dx, dy, _ = g.bearing(env.s)
    ids = set()
    assert len(d["options"]) <= 3
    heads = set()
    for i, n, progress in d["options"]:
        assert 2 <= n <= 6 and progress >= 0.15 and i not in ids
        ids.add(i)
        x = env.s.copy()
        for k in range(n):
            u = fs[i].action(g, x, k)
            if not k:
                assert u not in heads
                heads.add(u)
            x = env.predict_many([x], [u])[0]
            assert env.event(x) == 0 and g.clearance(x) > 0
            assert np.all(np.abs(env.feat(x) - env.feat(env.s)) <= RANGES)
        assert abs(dx * (x[0] - env.s[0]) + dy * (x[1] - env.s[1]) - progress) < 1e-8
    groups = d["access"]
    assert len(groups) == int(seq[j]["coarse_graphs"])
    assert all(set(k) <= ids for k in groups)
    q = d.get("ready")
    out = dict(
        options=len(ids),
        access=int(any(groups)),
        ready=int(bool(q)),
        eligible=0,
        distinct=0,
        valued=0,
        rerank=0,
        direct=0,
    )
    extra = added(env, g, fs, d, seq[j]) if added else []
    if not q:
        return out
    assert not q["tight"]
    # Recompute the final ranking using measured arrivals and logged Q terms.
    hits = {i: (gap, slack, m) for i, gap, slack, m in [*z["hits"], *extra]}
    choices = []
    plain = []
    aided = []
    for i, v, a, b in q["rows"]:
        gap, slack, m = hits[i]
        assert gap >= 0.12 and (slack >= 1 or m >= 0.35)
        assert abs(v - arrival_score(left - slack, gap, m, left)) < 1e-10
        assert abs(a) <= 1 and abs(b) <= 1
        assert not b or i in groups[-1]
        choices.append(fs[i].action(g, env.s))
        plain.append(v + 0.035 * a)
        aided.append(plain[-1] + 0.07 * b)
    if adjust is not None:
        aided = adjust(env, g, fs, d, aided)
    base, k = int(np.argmax(plain)), int(np.argmax(aided))
    assert (base, k) == (q["base"], q["choice"])
    assert q["changed"] == (choices[base] != choices[k])
    if rerank is not None:
        k = rerank(env, g, fs, d, seq[j], hits, choices, aided, k)
    assert action(seq[j]) == list(choices[k])
    advance = fs[q["rows"][k][0]].advance()
    if not int(seq[j]["event"]):
        assert advance.tolist() == json.loads(seq[j]["policy"])
    out.update(
        eligible=len(choices),
        distinct=len(set(choices)),
        valued=int(any(x[3] for x in q["rows"])),
        rerank=int(k != base),
        direct=int(q["changed"]),
    )
    return out


def checked(job):
    key, seq = job
    cls = dict(designs())[key[0]]
    if key[0].startswith(("low", "high")):
        shift_check(key)
    else:
        scene_check(key, cls)
    # Both planners share the nominal and conditional rollout contracts.
    rows = {}
    for arm in ARMS:
        audit_as = "R252" if arm in NAMP else arm
        rows[arm] = dict(episode(key, cls, audit_as, seq[arm]), arm=arm)
    pairs = [paired.compare(key, a, "R253", seq, rows) for a in ARMS if a != "R253"]
    first = []
    for j, (a, b) in enumerate(zip(seq["R252"], seq["R253"])):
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
        check = (
            inspect(key, cls, seq["R253"], j, y)
            if "discovery" in y
            else dict.fromkeys(
                (
                    "options",
                    "access",
                    "ready",
                    "eligible",
                    "distinct",
                    "valued",
                    "rerank",
                    "direct",
                ),
                0,
            )
        )
        first.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=j + 1,
                changed=int(action(a) != action(b)),
                diff_step=pairs[0]["action_step"],
                gain=pairs[0]["gain"],
                **check,
                **{
                    arm + "_" + field: rows[arm]["first_" + field]
                    for arm in NAMP
                    for field in ("depth", "span", "goal", "cpu", "calls", "late")
                },
                **{
                    arm + "_graph_ms": rec["engine"][0] / 1e6
                    for arm, rec in zip(NAMP, (x, y), strict=True)
                },
            )
        )
        break
    return list(rows.values()), pairs, first

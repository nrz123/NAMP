"""Physical replay of closed loops and branches, with blind same-state stratification."""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from experiments.flight197_run import flags
from experiments.flight207_run import PRE
from experiments.hover181 import stream
from scenarios.flight203 import Flight

EPS = 1e-6
TOL = 1e-10


def bill(c, t, kind, items):
    for n, h in items:
        costs(n, h)
    return dict(
        seed=c,
        task=t,
        kind=kind,
        decisions=len(items),
        calls=sum(z[0] for z in items),
        cpu=sum(z[1] for z in items),
        max_calls=max(z[0] for z in items),
        max_cpu=max(z[1] for z in items),
    )


def delta(x, y):
    return float(np.max(np.abs(np.subtract(x, y))))


def stage(hit, seen, last):
    if hit:
        return "first" if not seen else "kept" if last else "regained"
    return "lost" if seen else "before"


def check_request(r):
    costs(r["calls"], r["cpu"])
    assert np.max(np.abs(r["action"])) <= 1 and len(r["action"]) == 4
    assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
    assert len(r["contacts"]) == len(r["v"]) in (3, 4)
    assert np.isfinite(r["v"]).all()


def flight(c, t, a, f, keys):
    e = Flight(c, t)
    assert (f["seed"], f["task"], f["arm"]) == (c, t, a)
    assert f["checkpoint"] == keys[stream(c), a in PRE]
    log = f["log"]
    states = [e.s.copy()]
    counts = Counter()
    for r in log:
        assert not e.event(e.s) and e.steps < e.limit
        check_request(r)
        assert not r["blocked"] or a.endswith("off")
        assert len(r["paths"]) == len(r["codes"]) == len(r["contacts"])
        for path, codes, contacts in zip(r["paths"], r["codes"], r["contacts"], strict=True):
            assert len(path) == (0 if a.endswith("fine") else 3)
            assert len(codes) == len(contacts) == 1 + len(path)
            assert all(
                0 <= row[0] <= 1 + 1e-9 and (code == 1) == row[1]
                for code, row in zip(codes, contacts, strict=True)
            )
        counts.update(flags(r))
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
        states.append(e.s.copy())
    assert (e.event(e.s) or e.steps == e.limit) and e.event(e.s) == f["event"]
    prog = e.distance - np.linalg.norm(e.goal - states[min(4, e.steps)][:3])
    return dict(
        seed=c,
        task=t,
        arm=a,
        steps=e.steps,
        success=int(f["event"] == 1),
        unsafe=int(f["event"] == -1),
        timeout=int(f["event"] == 0),
        ret=f["event"] * e.gamma**e.steps,
        progress4=prog,
        **{
            k: int(counts[k])
            for k in ("fine", "moved", "strict", "extra", "coarse", "projected")
        },
        calls=sum(x["calls"] for x in log),
        cpu=sum(x["cpu"] for x in log),
        max_calls=max(x["calls"] for x in log),
        max_cpu=max(x["cpu"] for x in log),
        blocked=sum(r["blocked"] for r in log),
    ), states


def outcome(e, t, states, event):
    """states starts at the shared current state. Stop the four-step clock at termination."""
    n = len(states) - 1
    assert n > 0 and (event or t + n == e.limit)
    u = e.goal - states[0][:3]
    distance = np.linalg.norm(u)
    unit = u / distance
    # Common incoming momentum and wind cancel when comparing first-step velocities.
    return dict(
        ret=event * e.gamma**n,
        success=int(event == 1),
        unsafe=int(event == -1),
        event=event,
        steps=n,
        speed=float(unit @ states[1][6:9]),
        delta_speed=float(unit @ (states[1][6:9] - states[0][6:9])),
        advance=distance - np.linalg.norm(e.goal - states[min(n, 4)][:3]),
        early_fail=int(event == -1 and n <= 4),
    )


def replay(e, s, t, a, branch, bills):
    states = [s.copy()]
    actions = [a] + [r[0] for r in branch["log"]]
    for j, u in enumerate(actions):
        assert np.max(np.abs(u)) <= 1 and not e.event(states[-1]) and t + j < e.limit
        x = np.asarray(e.transition(states[-1], u))
        x[6:9] += e.wind[t + j]
        states.append(x)
    assert np.array_equal(branch["end"], states[-1])
    event = e.event(states[-1])
    assert branch["event"] == event
    bills.extend(z[1:] for z in branch["log"])
    return outcome(e, t, states, event)


def effect(ref, x, u, v):
    gap = u["ret"] - v["ret"]
    ok = not (u["early_fail"] or v["early_fail"])
    d = u["advance"] - v["advance"]
    s = u["speed"] - v["speed"]
    return dict(
        command=int(delta(ref["action"], x["action"]) > EPS),
        best=int(np.argmax(ref["q"]) != np.argmax(x["q"])),
        q_changed=int(delta(ref["q"], x["q"]) > 1e-9),
        value_changed=int(len(ref["v"]) != len(x["v"]) or delta(ref["v"], x["v"]) > 1e-9),
        better=int(gap > TOL),
        worse=int(gap < -TOL),
        gap=gap,
        win=int(u["success"] > v["success"]),
        loss=int(u["success"] < v["success"]),
        avoided=int(u["unsafe"] < v["unsafe"]),
        caused=int(u["unsafe"] > v["unsafe"]),
        safe4=int(ok),
        closer=int(ok and d > EPS),
        farther=int(ok and d < -EPS),
        progress_gap=d if ok else 0.0,
        velocity_gap=s,
        faster=int(s > EPS),
        slower=int(s < -EPS),
        full_event=u["event"],
        other_event=v["event"],
        full_n=u["steps"],
        other_n=v["steps"],
        full_speed=u["speed"],
        other_speed=v["speed"],
        full_gain=u["advance"],
        other_gain=v["advance"],
    )


def audit(c, t, bank, states):
    f = bank["full"]
    e = Flight(c, t)
    seen = last = False
    matched = []
    bills = []
    clocks = []
    for i, (r, pair) in enumerate(zip(f["log"], bank["pairs"], strict=True)):
        assert pair["cost"][0] == r["calls"]
        bills.append(pair["cost"])
        probes = pair["probes"]
        fine = probes["fine"]
        hit = flags(fine)["fine"]
        raw = flags(r)
        assert set(probes) == ({"off", "fine", "zero"} if raw["coarse"] else {"off", "fine"})
        assert all(len(entry) == 1 for entry in fine["contacts"])
        group = (
            "hit"
            if hit
            else "internal"
            if raw["fine"]
            else "coarse"
            if raw["moved"]
            else "neither"
        )
        assert group == pair["group"]
        exclusive = (
            group == "coarse" and raw["strict"] and not (fine["exact"] or fine["centers"])
        )
        s = states[i]
        u = outcome(e, i, states[i:], f["event"])
        label = stage(hit, seen, last)
        meta = dict(
            seed=c,
            task=t,
            step=i,
            group=group,
            phase=label,
            probe_hit=int(hit),
            full_hit=int(raw["fine"]),
            coarse_goal=int(raw["moved"]),
            strict=int(exclusive),
            origin=int(raw["projected"]),
            distance=float(np.linalg.norm(e.goal - s[:3])),
        )
        clocks.append(meta)
        labels = {tuple(r["action"]): "full"}
        results = {"full": u}
        for name, x in probes.items():
            check_request(x)
            bills.append([x["calls"], x["cpu"]])
            if not i:
                ref = bank[name]["log"][0]
                for field in ("q", "v", "action", "calls", "contacts", "exact", "centers"):
                    assert x[field] == ref[field]
            if name == "fine" and not (group == "coarse" or label == "first"):
                assert x["branch_key"] is None
                continue
            key = x["branch_key"]
            a = tuple(x["action"])
            if a not in labels:
                assert key not in results and key in pair["branches"]
                labels[a] = key
                results[key] = replay(e, s, i, a, pair["branches"][key], bills)
            assert labels[a] == key
            matched.append(dict(**meta, control=name, **effect(r, x, u, results[key])))
        assert set(pair["branches"]) == set(results) - {"full"}
        last = hit
        seen |= hit
    return clocks, matched, bill(c, t, "paired", bills)

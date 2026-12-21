"""Re-integrate R199 flights and evaluate fixed charts and source commands."""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import along, cell, physical, replay_goal
from experiments.flight197_run import flags
from experiments.flight199 import (
    CONFIG,
    DISTANCES,
    MODES,
    bounds,
    covered,
    histogram,
    read,
    unanimous,
)
from experiments.flight199_run import ARMS, PRE
from experiments.hover181 import stream
from namp.coordinates import FineFrame, project
from namp.inheritance import next_offset
from namp.training import _save
from scenarios.flight197 import Flight


def classify(e, frame, path, support):
    """Same fine source handles, same physical partition. No control or return labels."""
    exps = path["exp"]
    width = tuple(1 << x for x in exps[-1])
    offset = (0,) * len(width)
    for lower, upper in zip(exps, exps[1:]):
        offset = next_offset(offset, lower, upper)
    hist = histogram(support, width, offset)
    assert sum(map(sum, hist.values())) == len(support)
    for pt, code in support[::11]:
        k = pt
        for lower, upper in zip(exps, exps[1:]):
            k = project(k, lower, upper)
        assert k == tuple((np.array(pt) + offset) // width) and hist[k][code]
    out = {m: Counter() for m in (*MODES, "loo")}
    for pt, counts in hist.items():
        center = frame.physical(np.multiply(width, pt))
        event = e.event(center)
        box = covered(e, *bounds(frame, width, offset, pt)) or 0
        assert not box or counts[box] == sum(counts)
        for actual in (0, -1, 1):
            n = counts[actual]
            if not n:
                continue
            remain = counts.copy()
            remain[actual] -= 1
            loo = unanimous(remain) if sum(remain) else box
            for m, pred in zip(out, (event, box, unanimous(counts), loo), strict=True):
                z = out[m]
                z["samples"] += n
                z["mixed"] += n * (max(counts) < sum(counts))
                z["alone"] += n * (sum(counts) == 1)
                z["nonterminal"] += n * (actual == 0)
                z["fail"] += n * (actual == -1)
                z["goal"] += n * (actual == 1)
                z["false_fail"] += n * (actual != -1 and pred == -1)
                z["false_goal"] += n * (actual != 1 and pred == 1)
                z["hit_fail"] += n * (actual == -1 and pred == -1)
                z["hit_goal"] += n * (actual == 1 and pred == 1)
    return out


def paths(e, frame, episode):
    row = {}
    for when, levels, index in zip(("first", "last"), episode["initial"], (0, -1), strict=True):
        assert len(levels) == 4
        codes = episode["log"][0]["codes"][index]
        assert [x["root_code"] for x in levels] == codes
        for j, path in enumerate(levels):
            assert path["exp"][1:] == episode["first"]["paths"][index][:j]
            assert tuple(path["root"]) == cell(frame, path["exp"], e.s)
            assert path["positive"] == episode["log"][0]["contacts"][index][j][0]
            key = f"{when}_{j}_"
            row[key + "fail"] = int(codes[j] == -1)
            row[key + "depth"] = len(path["modal"])
            row[key + "positive"] = int(path["positive"] > 0 and codes[j] == 0)
            for wind in (False, True):
                data = along(e, frame, path, wind=wind)
                row[key + ("wind" if wind else "nominal")] = data["one"]
                if not wind:
                    row[key + "borrowed"] = data["borrowed_one"]
                    row[key + "conflict"] = data["terminal_conflict"]
        for metric in ("depth", "wind", "nominal"):
            prefix = f"{when}_"
            horizon = [row[f"{prefix}{j}_{metric}"] for j in range(4)]
            row[prefix + "best_" + metric] = max(horizon[1:])
            row[prefix + "longer_" + metric] = int(max(horizon[1:]) > horizon[0])
    return row


def verify(c, k, arm, episode, base):
    log = episode["log"]
    assert (c, k, arm) == (episode["seed"], episode["k"], episode["arm"])
    assert base["frame"] == episode["frame"]
    if arm in PRE:
        assert base["first"]["prior"] == episode["first"]["prior"]
        assert base["first"]["paths"][0][0] == episode["first"]["paths"][0][0]
    assert episode["initial"][0][0] == base["initial"][0][0]
    assert [r["step"] for r in episode["hits"]] == [i for i, r in enumerate(log) if r["strict"]]
    for x in episode["audit_costs"]:
        costs(*x)
    e, states = physical(c, k, [r["action"] for r in log])
    assert e.event(e.s) == episode["event"]
    for i, r in enumerate(log):
        costs(r["calls"], r["cpu"])
        assert np.array_equal(states[i + 1], r["state"]) and not e.event(states[i])
        assert all(r[key] == val for key, val in flags(r).items())
        assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
        assert len(r["codes"]) == len(r["contacts"]) == len(r["v"]) in (3, 4)
        for codes, part in zip(r["codes"], r["contacts"], strict=True):
            assert 1 < len(codes) == len(part) <= CONFIG.max_scales
            assert all((v == 1) == x[1] for v, x in zip(codes, part))
            if arm.removeprefix("trained_") != "center":
                assert -1 not in codes[1:]
    meta = dict(seed=c, distance=DISTANCES[k], arm=arm)
    frame = FineFrame(*episode["frame"])
    sim = Flight(c, DISTANCES[k])
    goals = []
    for hit in episode["hits"]:
        t = hit["step"]
        p = hit["path"]
        prob, edges = p["goal"]
        counter = hit["counter"]
        costs(counter["calls"], counter["cpu"])
        assert p["positive"] > 0 and p["root_code"] == 0 and log[t]["strict"]
        detail = dict(
            **meta,
            step=t + 1,
            iteration=hit["iteration"] + 1,
            level=hit["level"],
            depth=len(edges),
            within=t + len(edges) <= e.limit,
            weight=prob,
            borrowed=sum(int(x[-1]) for x in edges),
            changed=counter["changed"],
            dq=counter["dq"],
            dv=counter["dv"],
        )
        for physics in ("nominal", "wind"):
            out = replay_goal(sim, states[t], t, frame, p, physics == "wind")
            detail.update({physics + "_" + key: v for key, v in out.items()})
        goals.append(detail)
    codes = [x for r in log for x in r["codes"]]
    hit = [g for g in goals if g["within"]]
    row = dict(
        **meta,
        event=episode["event"],
        success=int(episode["event"] == 1),
        unsafe=int(episode["event"] == -1),
        steps=len(log),
        passes=len(codes),
        root_fail=sum(-1 in x[1:] for x in codes),
        root_goal=sum(1 in x[1:] for x in codes),
        fine_fail=sum(x[0] == -1 for x in codes),
        action_changed=int(
            not np.allclose(log[0]["action"], base["log"][0]["action"], atol=1e-6, rtol=0)
        ),
        first_direction_changed=int(
            episode["first"]["paths"][0][0] != base["first"]["paths"][0][0]
        ),
        **{
            m: sum(r[m] for r in log)
            for m in (
                "calls",
                "cpu",
                "strict",
                "fine",
                "coarse",
                "extra",
                "moved",
                "exact",
                "centers",
            )
        },
        **{
            "initial_" + m: int(log[0][m])
            for m in ("strict", "fine", "coarse", "extra", "moved", "exact", "centers")
        },
        **{"max_" + m: max(r[m] for r in log) for m in ("calls", "cpu")},
        strict_case=int(bool(goals)),
        within=len(hit),
        within_case=int(bool(hit)),
        nominal_goal=sum(r["nominal_event"] == 1 for r in hit),
        wind_goal=sum(r["wind_event"] == 1 for r in hit),
        both_goal=sum(r["wind_event"] == r["nominal_event"] == 1 for r in hit),
        exact_goal=sum(r["wind_exact"] for r in hit),
        caused=sum(r["changed"] for r in hit),
        **paths(sim, frame, episode),
    )
    return row, goals


def compare_runs(data, c, k):
    for left, right in (
        ("box", "center"),
        ("empirical", "center"),
        ("empirical", "box"),
        ("box_neg", "center"),
        ("root_neg", "center"),
        ("box_neg", "root_neg"),
        ("empirical_neg", "box_neg"),
        ("box", "box_neg"),
        ("trained_empirical", "trained_box"),
        *((a, a.removeprefix("trained_")) for a in ARMS if a.startswith("trained_")),
    ):
        a, b = data[left], data[right]

        def changed(key):
            return next(
                (
                    i + 1
                    for i, (x, y) in enumerate(zip(a["log"], b["log"]))
                    if not np.allclose(x[key], y[key], atol=1e-9, rtol=0)
                ),
                0,
            )

        step = changed("action")
        if not step:
            assert len(a["log"]) == len(b["log"]) and a["event"] == b["event"]
        left0, right0 = a["first"], b["first"]
        yield dict(
            seed=c,
            distance=DISTANCES[k],
            arm=left,
            reference=right,
            root_error=int(data["center"]["log"][0]["codes"][0][-1] == -1),
            prior_tv=float(np.abs(np.subtract(left0["prior"], right0["prior"])).sum() / 2),
            direction=int(left0["paths"][0][0] != right0["paths"][0][0]),
            first_q_change=changed("q"),
            first_action_change=step,
            outcome_change=int(a["event"] != b["event"]),
            gain=int(a["event"] == 1) - int(b["event"] == 1),
        )


def case(spec):
    root, folder, c, digests = spec
    path = root / f"{c}.json.gz"
    if folder:
        flights = [{a: read(folder / f"{c}_{k}_{a}.json.gz") for a in ARMS} for k in range(3)]
    else:
        flights = read(path)
    rows, goals, labels, changes = [], [], [], []
    for k, data in enumerate(flights):
        base = data["center"]
        changes.extend(compare_runs(data, c, k))
        for arm in ARMS:
            assert data[arm]["checkpoint"] == digests[stream(c), arm]
            row, group = verify(c, k, arm, data[arm], base)
            rows.append(row)
            goals.extend(group)
        frame = FineFrame(*base["frame"])
        e = Flight(c, DISTANCES[k])
        for j, p in enumerate(base["initial"][0][1:], 1):
            for m, z in classify(e, frame, p, base["support"]).items():
                labels.append(dict(seed=c, distance=e.distance, scale=j, mode=m, **z))
    if folder:
        _save(path, flights)
    return rows, goals, labels, changes

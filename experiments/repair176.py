"""固定首档，复核不利分支中的替代行为。独立复核仍逐步调用完整规划器。"""

import argparse
from copy import copy
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.gate173 import rank
from experiments.horizon_audit import CFG, Exhausted, command
from experiments.reselect import CAP, WINDOW, Meter, base, picks
from namp import policy
from namp.planner import Planner
from namp.training import _save

NEW = range(176101, 176133)
ARCHIVE = base.ARCHIVE.parent / "portability176"
ARMS = "ABCDE"


def score(rows, items):
    return rank(rows, items, "C")


DROP = 0.10


def alternatives(candidates, cmd):
    by = {}
    for action, value in candidates:
        code = command(action)
        by[code] = max(by.get(code, -np.inf), float(value))
    return [[k, by[k]] for k in sorted(by, key=by.get, reverse=True) if k != cmd]


def independent(p, state, room, memo):
    """相同初态种子、同一学习快照的独立查询。缓存也照原价计费。"""
    key = tuple(state)
    if key in memo:
        return memo[key] if memo[key]["cost"] <= room else None
    b = Meter(p.boundary.env.seed)
    b.limit_calls = room
    try:
        probe = Planner(b, CFG)
        assert np.array_equal(probe.h, p.h) and b.calls == 45
        probe.C = p.C
        probe.tree = {k: copy(v) for k, v in p.tree.items()}
        probe.legacy = p.legacy.copy()
        probe.branch = p.branch
        b.s = np.array(state, float)
        b.steps = int(state[2])
        b.calls += b.steps
        d = probe.plan()
        assert all(w["search"] and w["priors"] == 3 for w in d.passes)
        value = next(v for a, v in d.candidates if a == d.action)
        memo[key] = dict(
            cmd=command(d.action),
            score=value,
            options=alternatives(d.candidates, command(d.action)),
            state=b.s.tolist(),
            cost=b.calls - b.steps,
            paths=[w["path"] for w in d.passes],
        )
        return memo[key]
    except Exhausted:
        assert b.calls - b.steps == room
        return None


def rollout(p, rows, j, room, memo, *, start=None, keep=0, alt=None):
    """原复核或分叉后的增量计算。keep 为无需再次推进的动作数。"""
    parent = p.boundary.env
    model = Meter(parent.seed)
    model.limit_calls = room
    s = parent.s.copy() if start is None else np.array(start, float)
    path = rows[j]["tail"]
    cmd = rows[j]["cmd"] if alt is None else alt
    plans = []
    seq = []
    status = "limit"
    delta = 0.0
    cost = 0
    for h in range(keep + 1, len(path["seq"]) + 1):
        if cost >= room:
            break
        s = model.predict(s, [cmd / 2])
        seq.append(cmd)
        cost += 1
        if model.event(s):
            status = "failed"
            delta = -path["mass"] * parent.gamma**h
            break
        if s[2] >= parent.limit:
            status = "end"
            break
        d = independent(p, s, room - cost, memo)
        if d is None:
            cost = room
            break
        plans.append(d)
        cmd = d["cmd"]
        cost += d["cost"]
        if h == len(path["seq"]):
            status = "extended"
            delta = path["mass"] * parent.gamma**h * d["score"]
    return dict(
        index=j, seq=seq, plans=plans, arrived=s.tolist(), cost=cost, status=status, delta=delta
    )


def pivot(item, k):
    if k == "B" or item["delta"] >= 0:
        return None
    vals = [p["score"] for p in item["plans"]]
    if item["status"] == "failed":
        vals.append(-1.0)
    if k == "D":
        return next((h for h in range(1, len(vals)) if vals[h - 1] - vals[h] >= DROP), None)
    return next((h for h, v in enumerate(vals[:-1], 1) if v < 0), None)


def schedule(p, rows, k, cost, memo):
    room = CAP - cost
    js = picks(rows)
    items = []
    trials = []
    keep = None
    best = 0
    if js:
        orig = rollout(p, rows, js[0], room, memo)
        items.append(orig)
        room -= orig["cost"]
        keep = pivot(orig, k)
        if keep is not None:
            at = orig["plans"][keep - 1]
            top = orig["delta"]
            for cmd, _ in at["options"][: 2 if k == "E" else 1]:
                if not room:
                    break
                z = rollout(p, rows, js[0], room, memo, start=at["state"], keep=keep, alt=cmd)
                trials.append(z)
                room -= z["cost"]
                if z["status"] != "limit" and z["delta"] > top:
                    top = z["delta"]
                    best = len(trials)
        if len(js) > 1:
            second = rollout(p, rows, js[1], room, memo)
            items.append(second)
            room -= second["cost"]
    assert room >= 0
    return dict(items=items, keep=keep, trials=trials, best=best, extra=CAP - cost - room)


def applied(z):
    if not z["best"]:
        return z["items"]
    first = z["items"][0]
    trial = z["trials"][z["best"] - 1]
    return [dict(first, delta=trial["delta"], status=trial["status"])] + z["items"][1:]


def review(p, d, a, cost, memo):
    rows = base.features(p, d)
    graph = p.memory.graph
    obs = a == "A" and d.step + 1 in WINDOW
    data = {}
    choices = {}

    def choose(items):
        v = score(rows, items)
        return policy.execution_choice(p, graph, graph.root, v, int(v.argmax()))

    choices["A"] = choose([])
    for k in "BCDE" if obs else a if a != "A" else "":
        z = schedule(p, rows, k, cost, memo)
        z["shadow"] = choose(z["items"])
        choices[k] = choose(applied(z))
        data[k] = z
    assert rows[choices["A"]]["action"] == d.action and d.verification["calls"] == 0
    j = choices[a]
    if j != choices["A"]:
        d = replace(d, action=rows[j]["action"])
        p._decision_ticket = d
    return d, dict(rows=rows, choices=choices, data=data)


def run(g, c, a, memo):
    def decision(p, d, arm, cost):
        return review(p, d, a, cost, memo)

    with patch.object(base, "decide", decision):
        result = base.run(g, c, "A")
    result["arm"] = a
    for step, log in zip(result["steps"], result["logs"], strict=True):
        extra = 0 if a == "A" else log["data"][a]["extra"]
        step["cost"] += extra
        result["calls"] += extra
        assert step["cost"] <= CAP
    return result


def job(spec):
    folder, g, c = spec
    memo = {}
    for a in ARMS:
        path = folder / f"{g}_{c}_{a}.json.gz"
        if path.exists():
            continue
        r = run(g, c, a, memo)
        _save(path, r)
        print(g, c, a, len(r["steps"]), len(memo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for c in NEW for g in "ab"]))

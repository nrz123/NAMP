"""R171 主轨迹复用 R170 执行框架，外部比较固定前缀、逐步改选和双档复核。"""

import argparse
from copy import copy
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import tail_audit as base
from experiments.horizon_audit import CFG, Exhausted, Meter, command
from namp import policy
from namp.planner import Planner
from namp.training import _save

ARCHIVE = base.ARCHIVE.parent / "portability171"
NEW = range(171101, 171133)
ARMS = "ABCD"
CAP = base.CAP
WINDOW = base.WINDOW


def picks(rows):
    valid = base.eligible(rows)
    if not valid:
        return []
    first = max(valid, key=lambda j: rows[j]["priority"])
    rest = [j for j in valid if j != first]
    return [first] + ([max(rest, key=lambda j: rows[j]["A"])] if rest else [])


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
            cost=b.calls - b.steps,
            paths=[w["path"] for w in d.passes],
        )
        return memo[key]
    except Exhausted:
        assert b.calls - b.steps == room
        return None


def rethink(p, rows, j, room, memo):
    """首行为固定，复核只调用名义模型，从不读取实际未来扰动。"""
    parent = p.boundary.env
    model = Meter(parent.seed)
    model.limit_calls = room
    s = parent.s.copy()
    path = rows[j]["tail"]
    cmd = rows[j]["cmd"]
    plans = []
    seq = []
    status = "limit"
    delta = 0.0
    cost = 0
    for h in range(1, len(path["seq"]) + 1):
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
    assert 0 <= cost <= room
    return dict(
        index=j, seq=seq, plans=plans, arrived=s.tolist(), cost=cost, status=status, delta=delta
    )


def values(rows, items):
    scores = np.array([r["A"] for r in rows])
    for z in items:
        r = rows[z["index"]]
        for i, v in enumerate(rows):
            if r["cmd"] == v["cmd"] and v["tail"] == r["tail"]:
                scores[i] += z["delta"]
    return scores


def used(log, a):
    return log["fixed"] if a == "B" else log["free"][: {"A": 0, "C": 1, "D": 2}[a]]


def review(p, d, arm, cost, memo):
    rows = base.features(p, d)
    obs = arm == "A" and d.step + 1 in WINDOW
    js = picks(rows)
    room = CAP - cost
    fixed = []
    free = []
    if js and (obs or arm == "B"):
        fixed.append(base.extend(p, rows, js[0], room))
    if obs or arm in "CD":
        for j in js[: 1 if arm == "C" else 2]:
            z = rethink(p, rows, j, room, memo)
            free.append(z)
            room -= z["cost"]
    choices = {}
    log = dict(rows=rows, choices=choices, fixed=fixed, free=free)
    g = p.memory.graph
    for key in ARMS if obs else dict.fromkeys("A" + arm):
        v = values(rows, used(log, key))
        choices[key] = policy.execution_choice(p, g, g.root, v, int(v.argmax()))
    assert rows[choices["A"]]["action"] == d.action and d.verification["calls"] == 0
    if choices[arm] != choices["A"]:
        d = replace(d, action=rows[choices[arm]]["action"])
        p._decision_ticket = d
    return d, log


def run(g, c, a, memo):
    def decision(p, d, arm, cost):
        return review(p, d, a, cost, memo)

    with patch.object(base, "decide", decision):
        # R170 的主循环仅对 D 从 probes 字段扣款。这里统一用 A 入口，在外层加回已限额的各项。
        r = base.run(g, c, "A")
    r["arm"] = a
    for step, log in zip(r["steps"], r["logs"], strict=True):
        extra = sum(z["cost"] for z in used(log, a))
        step["cost"] += extra
        r["calls"] += extra
        assert step["cost"] <= CAP
    return r


def job(spec):
    folder, g, c = spec
    memo = {}
    for a in "ADCB":
        target = folder / f"{g}_{c}_{a}.json.gz"
        if target.exists():
            continue
        r = run(g, c, a, memo)
        _save(target, r)
        print(g, c, a, len(r["steps"]), len(memo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for c in NEW for g in "ab"]))

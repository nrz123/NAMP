"""R172 只改变根决策的复核次序和候选范围。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.reselect import CAP, WINDOW, base, picks, rethink, values
from namp import policy
from namp.training import _save

ARCHIVE = base.ARCHIVE.parent / "portability172"
NEW = range(172101, 172133)
ARMS = "ABCD"


def checked(rows, items):
    return {rows[z["index"]]["cmd"] for z in items if z["status"] != "limit"}


def scores(rows, items, restrict):
    v = values(rows, items)
    allowed = checked(rows, items)
    if restrict and allowed:
        for i, r in enumerate(rows):
            if r["cmd"] not in allowed:
                v[i] = -np.inf
    return v


def target(rows, items, leader, rng=None):
    if items and items[-1]["status"] == "limit":
        return None, "limit"
    done = checked(rows, items)
    r = rows[leader]
    if r["cmd"] in done:
        return None, "checked"
    if not r["tail"]:
        return None, "closed"
    if rng is None or not items:
        return leader, None
    pending = {}
    for i, x in enumerate(rows):
        if x["cmd"] not in done and x["tail"]:
            prev = pending.get(x["cmd"])
            if prev is None or x["A"] > rows[prev]["A"]:
                pending[x["cmd"]] = i
    return int(rng.choice(list(pending.values()))), None


def follow(rows, choose, probe, room, rng=None):
    items = []
    leaders = []
    while True:
        j = choose(items, False)
        leaders.append(j)
        k, stop = target(rows, items, j, rng)
        if k is None or not room:
            return dict(items=items, leaders=leaders, stop=stop or "limit")
        z = probe(k, room)
        items.append(z)
        room -= z["cost"]
        assert room >= 0 and len(items) <= 5


def evidence(log, a):
    if a == "A":
        return []
    return log["fixed"] if a in "BC" else log[a]["items"]


def review(p, d, a, cost, memo):
    rows = base.features(p, d)
    g = p.memory.graph
    obs = a == "A" and d.step + 1 in WINDOW

    def choose(items, restrict):
        v = scores(rows, items, restrict)
        return policy.execution_choice(p, g, g.root, v, int(v.argmax()))

    def probe(j, room):
        return rethink(p, rows, j, room, memo)

    original = choose([], False)
    assert rows[original]["action"] == d.action and d.verification["calls"] == 0
    choices = dict(A=original)
    log = dict(rows=rows, choices=choices)
    if obs or a in "BC":
        fixed = []
        room = CAP - cost
        for j in picks(rows):
            z = probe(j, room)
            fixed.append(z)
            room -= z["cost"]
        log["fixed"] = fixed
        choices["B"] = choose(fixed, False)
        choices["C"] = choose(fixed, True)
    if obs or a == "D":
        log["D"] = follow(rows, choose, probe, CAP - cost)
        choices["D"] = log["D"]["leaders"][-1]
    if obs:
        rng = np.random.default_rng([172, p.boundary.env.seed, d.step])
        log["R"] = follow(rows, choose, probe, CAP - cost, rng)
        choices["R"] = log["R"]["leaders"][-1]
    j = choices[a]
    if j != original:
        d = replace(d, action=rows[j]["action"])
        p._decision_ticket = d
    return d, log


def run(g, c, a, memo):
    def decision(p, d, arm, cost):
        return review(p, d, a, cost, memo)

    with patch.object(base, "decide", decision):
        # 复用 R170 完整主循环。独立分支受剩余预算硬限制，在外部计入本组开销。
        r = base.run(g, c, "A")
    r["arm"] = a
    for step, log in zip(r["steps"], r["logs"], strict=True):
        extra = sum(z["cost"] for z in evidence(log, a))
        step["cost"] += extra
        r["calls"] += extra
        assert step["cost"] <= CAP
    return r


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

"""双档硬分配与共同深度。独立复核仍逐步调用完整规划器。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.gate173 import rank
from experiments.reselect import CAP, WINDOW, Meter, base, independent, picks, rethink
from namp import policy
from namp.training import _save

NEW = range(174101, 174133)
ARCHIVE = base.ARCHIVE.parent / "portability174"
ARMS = "ABCDE"


def score(rows, items):
    return rank(rows, items, "C")


def sequential(p, rows, js, room, memo, split):
    items = []
    left = room
    for i, j in enumerate(js):
        cap = (room + 1 - i) // 2 if split and len(js) == 2 else left
        z = rethink(p, rows, j, cap, memo)
        items.append(z)
        left -= z["cost"]
    return dict(
        items=items,
        extra=room - left,
        stop="split" if split and len(js) == 2 else "serial",
        rounds=[],
    )


def deepen(rows, js, room, adaptive, query):
    """提交整层结果。中断层留在轨迹中供核账，不能用于排序。"""
    maximum = min(len(rows[j]["tail"]["seq"]) for j in js)
    active = list(js)
    estimate = {j: CAP - room + 1 for j in js}
    items = {}
    rounds = []
    stop = "target"
    left = room
    for h in range(1, maximum + 1):
        need = sum(estimate[j] for j in active)
        if adaptive and need > left:
            stop = "forecast"
            break
        if not left:
            stop = "limit"
            break
        layer = []
        rounds.append(layer)
        for j in active:
            if not left:
                break
            z = query(j, items.get(j), left)
            left -= z["paid"]
            assert left >= 0
            layer.append(z)
            if z["status"] == "limit":
                break
        if len(layer) < len(active) or layer[-1]["status"] == "limit":
            stop = "limit"
            break
        for z in layer:
            j = z["index"]
            old = items.get(j, {})
            plans = old.get("plans", []) + ([z["plan"]] if z["plan"] else [])
            estimate[j] = z["paid"]
            items[j] = dict(
                index=j,
                plans=plans,
                seq=old.get("seq", []) + [z["cmd"]],
                arrived=z["arrived"],
                status=z["status"],
                cost=old.get("cost", 0) + z["paid"],
                delta=z["delta"],
            )
        active = [j for j in active if items[j]["status"] == "extended"]
        if not active:
            stop = "terminal"
            break
    return dict(items=list(items.values()), extra=room - left, stop=stop, rounds=rounds)


def schedule(p, rows, k, cost, memo):
    js = picks(rows)
    room = CAP - cost
    if len(js) < 2 or k in "BC":
        return sequential(p, rows, js, room, memo, k == "C")
    env = p.boundary.env
    model = Meter(env.seed)
    model.limit_calls = room

    def step(j, old, left):
        cmd = old["plans"][-1]["cmd"] if old else rows[j]["cmd"]
        s = model.predict(old["arrived"] if old else env.s, [cmd / 2])
        h = 1 + len(old["seq"]) if old else 1
        plan = None
        if model.event(s):
            status, paid, value = "failed", 1, -1
        elif s[2] >= env.limit:
            status, paid, value = "end", 1, 0
        else:
            plan = independent(p, s, left - 1, memo)
            if plan is None:
                status, paid, value = "limit", left, 0
            else:
                status, paid, value = "extended", 1 + plan["cost"], plan["score"]
        return dict(
            index=j,
            cmd=cmd,
            arrived=s.tolist(),
            plan=plan,
            status=status,
            paid=paid,
            delta=rows[j]["tail"]["mass"] * env.gamma**h * value,
        )

    return deepen(rows, js, room, k == "E", step)


def review(p, d, a, cost, memo):
    rows = base.features(p, d)
    graph = p.memory.graph
    obs = a == "A" and d.step + 1 in WINDOW
    data = {}
    choices = {}
    for k in ARMS if obs else dict.fromkeys("A" + a):
        if k != "A":
            data[k] = schedule(p, rows, k, cost, memo)
        v = score(rows, data[k]["items"] if k != "A" else [])
        choices[k] = policy.execution_choice(p, graph, graph.root, v, int(v.argmax()))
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

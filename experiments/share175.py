"""首查固定份额与趋势分配。独立复核仍逐步调用完整规划器。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.gate173 import rank
from experiments.reselect import CAP, WINDOW, Meter, base, independent, picks, rethink
from namp import policy
from namp.training import _save

NEW = range(175101, 175133)
ARCHIVE = base.ARCHIVE.parent / "portability175"
ARMS = "ABCDEF"


def score(rows, items):
    return rank(rows, items, "C")


SHARES = {"C": 50, "D": 70, "E": 85, "F": 50}


def quota(room, share):
    return (room * share + 99) // 100


def update(share, plans):
    if plans[-1]["score"] < 0:
        return 85
    if len(plans) > 1 and plans[-1]["score"] < plans[-2]["score"]:
        return max(share, 70)
    return share


def adaptive(p, rows, j, room, memo):
    """首查已完成的后继评分只能影响此后的额度。"""
    parent = p.boundary.env
    model = Meter(parent.seed)
    model.limit_calls = room
    s = parent.s.copy()
    path = rows[j]["tail"]
    cmd = rows[j]["cmd"]
    seq, plans, raises = [], [], []
    cost = 0
    share = 50
    status, delta = "limit", 0.0
    for h in range(1, len(path["seq"]) + 1):
        cap = quota(room, share)
        if cost >= cap:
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
        d = independent(p, s, cap - cost, memo)
        if d is None:
            cost = cap
            break
        plans.append(d)
        cmd = d["cmd"]
        cost += d["cost"]
        if h == len(path["seq"]):
            status = "extended"
            delta = path["mass"] * parent.gamma**h * d["score"]
        else:
            nxt = update(share, plans)
            if nxt != share:
                raises.append([h, cost, nxt])
                share = nxt
    return (
        dict(
            index=j,
            seq=seq,
            plans=plans,
            arrived=s.tolist(),
            cost=cost,
            status=status,
            delta=delta,
        ),
        share,
        raises,
    )


def schedule(p, rows, k, cost, memo):
    js = picks(rows)
    room = CAP - cost
    split = len(js) == 2 and k != "B"
    share = SHARES[k] if split else 100
    items, raises = [], []
    if js:
        if split and k == "F":
            item, share, raises = adaptive(p, rows, js[0], room, memo)
        else:
            item = rethink(p, rows, js[0], quota(room, share), memo)
        items.append(item)
        if len(js) == 2:
            second = room - (quota(room, share) if split else item["cost"])
            items.append(rethink(p, rows, js[1], second, memo))
    extra = sum(v["cost"] for v in items)
    assert 0 <= extra <= room
    return dict(
        items=items,
        extra=extra,
        share=share,
        raises=raises,
        stop="split" if split else "serial",
    )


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

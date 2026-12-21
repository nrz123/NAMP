"""R173 条件双档复核。复用 R172 的固定复核顺序、完整规划与计费。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.schedule172 import CAP, WINDOW, base, checked, picks, rethink, scores
from namp import policy
from namp.training import _save

NEW = range(173101, 173133)
ARCHIVE = base.ARCHIVE.parent / "portability173"
ARMS = "ABCDE"


def confidence(z, n):
    if z["status"] in ("limit", "end"):
        return 0.0
    plans = z["plans"]
    if z["status"] == "failed":
        terminal = -1
    else:
        assert z["status"] == "extended"
        terminal = plans[-1]["score"]
        plans = plans[:-1]
    matches = sum(int(np.sign(p["score"]) == np.sign(terminal)) for p in plans)
    return (n / 2) * (1 + matches) / (1 + len(plans))


def rank(rows, items, a):
    assert a in ARMS
    count = len(checked(rows, items))
    if a == "A" or (a == "D" and count < 2):
        return scores(rows, [], False)
    if a == "E":
        items = [dict(z, delta=z["delta"] * confidence(z, count)) for z in items]
    return scores(rows, items, a in "CD" and count == 2)


def review(p, d, a, cost, memo):
    rows = base.features(p, d)
    graph = p.memory.graph
    obs = a == "A" and d.step + 1 in WINDOW
    items = []
    if a != "A" or obs:
        room = CAP - cost
        for j in picks(rows):
            z = rethink(p, rows, j, room, memo)
            items.append(z)
            room -= z["cost"]
    choices = {}
    for k in ARMS if obs or a != "A" else "A":
        v = rank(rows, items, k)
        choices[k] = policy.execution_choice(p, graph, graph.root, v, int(v.argmax()))
    assert rows[choices["A"]]["action"] == d.action and d.verification["calls"] == 0
    j = choices[a]
    if j != choices["A"]:
        d = replace(d, action=rows[j]["action"])
        p._decision_ticket = d
    return d, dict(rows=rows, choices=choices, items=items)


def run(g, c, a, memo):
    def decision(p, d, arm, cost):
        return review(p, d, a, cost, memo)

    with patch.object(base, "decide", decision):
        # 主循环只向主规划收费。额外复核独立限制在剩余额度内，逐步加回。
        result = base.run(g, c, "A")
    result["arm"] = a
    for step, log in zip(result["steps"], result["logs"], strict=True):
        extra = 0 if a == "A" else sum(z["cost"] for z in log["items"])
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

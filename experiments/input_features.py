"""只读观测实际选向前的图。不会向规划器的缓存、参数或方差表写数据。"""

import argparse
from copy import copy
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.diverse import _save, read
from experiments.input_grid import TASK_ORDER
from experiments.input_replay import ARCHIVE as PREVIOUS
from experiments.input_replay import trace
from experiments.ranking import STREAMS
from namp import search, uncertainty
from namp.graph import FAIL, GOAL, event_of
from namp.inheritance import geometry

ARCHIVE = PREVIOUS.parent / "portability158"


def position(local, point, width, offset):
    """粗点 k 对应细格 [k*w-b, (k+1)*w-b)，中心需计入最细单元的半格。"""
    w = np.asarray(width)
    center = w * point - offset + (w - 1) / 2
    delta = (local - center) / w
    assert np.max(np.abs(delta)) <= 0.5000000001
    return delta.tolist()


def inspect_chain(p, graph, chain):
    g = copy(graph)
    grid = geometry(g)
    # 选向时图尚未进入本轮回传。只在副本上绑定上一次已提交的同分区方差表。
    g.variance = p.memory.full_variance.get(grid, {})
    root = np.asarray(g.points[g.root])
    delta = position(p.boundary.local(p.plan_root), root, *grid)
    points = []
    for i, mass in chain["arrivals"].items():
        if mass <= 0:
            continue
        key = g.points[i]
        j = int(chain["selected"][i])
        row = g.rows[i][j]
        loc = np.asarray(key) - root
        # 只读链选中的出边。终止锚点没有空间标签时单独标明。
        events = []
        for (lab, _), prob in row.prob.items():
            event = event_of(lab)
            if event in (FAIL, GOAL) and prob > 0:
                dst = (loc + lab[1]).tolist() if lab[0] == "delta" else None
                events.append([event[1], prob, dst])
        reward = sum(v for e, v in row.rewards.items() if e in row.prob)
        var = uncertainty.variance(g, i, j, p.c, p.layer_decay)
        points.append(
            dict(
                loc=loc.tolist(),
                mass=mass,
                assigned=g.assigned(i),
                v=g.read(i),
                hint=g.hints.get(i),
                reward=reward,
                events=events,
                var=g.variance.get(key),
                edge_var=var,
            )
        )
    return dict(delta=delta, points=points)


def observe(wanted, output):
    original = search.choose_direction
    counts = {}

    def intercept(p, graph, chain):
        step = p.boundary.env.steps
        level = counts.get(step, 0)
        take = wanted.get(step) == level and len(search.candidates(p, graph.exp))
        if take:
            snapshot = inspect_chain(p, graph, chain)
        credit = original(p, graph, chain)
        if credit is not None:
            counts[step] = level + 1
            if take:
                output.append(snapshot)
        return credit

    return patch.object(search, "choose_direction", intercept)


def history(spec):
    folder, t, g = spec
    inputs = []
    rows = [
        r for r in read(PREVIOUS / "historical.json.gz") if r["task"] == t and r["stream"] == g
    ]
    hook = None

    def start(case, state):
        nonlocal hook
        if hook:
            hook.stop()
        levels = {r["step"]: r["level"] for r in rows if r["case"] == case}
        hook = observe(levels, inputs)
        hook.start()

    try:
        assert trace(t, g, start) == rows
    finally:
        if hook:
            hook.stop()
    assert len(inputs) == len(rows)
    _save(folder / f"{t}_{g}.json.gz", inputs)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(folder, t, g) for t in TASK_ORDER for g in STREAMS]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(history, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.folder, args.workers)

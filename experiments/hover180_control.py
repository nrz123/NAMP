"""独立控制对照与状态扩散测量。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from experiments.hover180 import CAP, TEST, Hover
from namp.training import _save
from namp.trajectory import stage


def spread(c):
    rng = np.random.default_rng(c + 210000)
    e = Hover(c)
    states = np.tile(e.s, (128, 1))
    first = np.full(len(states), 9)
    rows = []
    for t in range(1, 9):
        states = np.asarray(
            [e.predict(s, a) for s, a in zip(states, rng.uniform(-1, 1, (128, 4)), strict=True)]
        )
        first = np.minimum(first, [t if e.event(s) else 9 for s in states])
        if t in (1, 2, 4, 8):
            eig = np.linalg.eigvalsh(np.cov((states / e.scales).T))
            rows.append(
                dict(
                    case=c,
                    t=t,
                    position=float(np.sqrt(np.var(states[:, :3], axis=0).sum())),
                    speed=float(np.sqrt(np.var(states[:, 6:9], axis=0).sum())),
                    rank=float(eig.sum() ** 2 / (eig @ eig)),
                    exits=int((first <= t).sum()),
                )
            )
    return rows


def optimize(e, rng, center):
    h = min(e.limit - e.steps, 12)
    mean = center[:h].copy()
    std = np.full_like(mean, 0.65)
    best = -float("inf")
    size = CAP // (3 * 12)
    for _ in range(3):
        candidates = np.clip(rng.normal(mean, std, (size, h, 4)), -1.0, 1.0)
        candidates[0] = mean
        candidates[1] = 0.0
        totals = []
        for seq in candidates:
            s = e.s
            value = 0.0
            for i, a in enumerate(seq, 1):
                s = e.predict(s, a)
                flag = e.event(s)
                value += e.gamma**i * (flag or e.waypoint_reward(s))
                if flag:
                    break
            totals.append(value)
            if value > best:
                best = value
                chosen = seq.copy()
        elite = candidates[np.argsort(-np.array(totals), kind="stable")[:12]]
        mean = elite.mean(axis=0)
        std = np.maximum(0.08, elite.std(axis=0))
    return chosen[0], np.vstack((chosen[1:], np.zeros((1, 4))))


def control(c, arm):
    e = Hover(c)
    rng = np.random.default_rng(c + 220000)
    center = np.zeros((12, 4))
    steps = []
    while e.steps < e.limit and not e.event(e.s):
        before = e.calls
        cpu = process_time()
        start = perf_counter()
        if arm == "cem":
            a, center = optimize(e, rng, center)
        else:
            assert arm == "zero"
            a = np.zeros(4)
        wall = perf_counter() - start
        cpu = process_time() - cpu
        paid = e.calls - before
        assert paid <= CAP
        e.step(a)
        steps.append(
            dict(action=a, state=e.s.tolist(), reward=stage(e), cpu=cpu, wall=wall, calls=paid)
        )
    return dict(case=c, arm=arm, steps=steps, spread=spread(c) if arm == "zero" else [])


def job(spec):
    folder, c, arm = spec
    path = folder / f"{c}_{arm}.json.gz"
    if path.exists():
        return
    z = control(c, arm)
    _save(path, z)
    print(c, arm, len(z["steps"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers) as pool:
        list(
            pool.imap_unordered(
                job, [(args.folder, c, a) for a in ("zero", "cem") for c in TEST]
            )
        )

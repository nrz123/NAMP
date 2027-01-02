"""Fit once on R244's archived R243 states, with new training winds only."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight244 import COLUMNS, SEEDS, STRESS
from benchmarks.flight244_local import follow
from namp.recovery import evidence, features
from namp.timed_review import corrections
from scenarios.flight245 import RecoveryFlight


def rows(folder):
    scenes = dict(courses())
    data = trials(folder.glob("*_R243.csv"), COLUMNS)
    assert {k[1] for k in data} == set(SEEDS) | set(STRESS)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        assert arm == "R243"
        if not any("local" in read(r) for r in seq):
            continue
        env = scenes[scene](seed, task)
        env.call_budget = 8000
        g = RecoveryFlight(env)
        expected = None
        for i, r in enumerate(seq):
            if r["cut"]:
                break
            env.begin()
            g.observe(env.s, expected)
            local = read(r).get("local")
            if local and local["accepted"] >= 0:
                left = env.limit - env.steps
                opts = list(corrections(left))
                # One disjoint block of training draws per decision.
                offset = (
                    610000000
                    + (
                        (seed - SEEDS.start) * 16
                        + list(scenes).index(scene) * 2
                        + int(task == "still")
                    )
                    * 256
                    + i * 16
                )
                actual = env.wind[i:].copy()
                winds = np.zeros((18, left, 3))
                winds[:2] = g.sequence(env.s, left)
                try:
                    for m in range(16):
                        env.resample_future(offset + m)
                        winds[m + 2] = env.wind[i:]
                finally:
                    env.wind[i:] = actual
                for row in local["routes"]:
                    j, gap, margin, spare, slack, _ = row
                    if gap < 0.12 or slack <= 0 or (not spare and margin < 0.35):
                        continue
                    y, clear = follow(env, g, opts[j], winds)
                    x = features(row, left, g.scale) + evidence(y[:2], clear[:2])
                    yield dict(
                        scene=scene,
                        seed=seed,
                        task=task,
                        step=i + 1,
                        option=j,
                        offset=offset,
                        wins=int(sum(y[2:] == 1)),
                        **{f"x{k}": float(v) for k, v in enumerate(x)},
                    )
            u = action(r)
            expected = env.predict(env.s, u)
            env.step(u)


def fit(x, y):
    # Ridge logistic regression, one unit of weight per candidate.
    b = np.zeros(x.shape[1])
    ridge = np.eye(len(b)) * 0.5
    ridge[0, 0] = 0
    for _ in range(25):
        p = 1 / (1 + np.exp(-x @ b))
        h = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        d = np.linalg.solve(h, x.T @ (p - y) + ridge @ b)
        b -= d
        if abs(d).max() < 1e-12:
            break
    return tuple(round(float(c), 9) for c in b)


def train(data):
    x = np.array([[1] + [float(r[f"x{k}"]) for k in range(10)] for r in data])
    y = np.array([int(r["wins"]) / 16 for r in data])
    return fit(x[:, :8], y), fit(x, y)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    data = list(rows(args.archive))
    args.dest.mkdir(exist_ok=True, parents=True)
    write(args.dest / "train.csv", data)
    a, b = train(data)
    print(len(data), a, b)

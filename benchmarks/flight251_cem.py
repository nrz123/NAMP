"""Exploratory CEM comparison with the same causal conditional mean as R251."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks import flight240 as runner
from benchmarks.flight247_reference import ROUNDS, optimize, scores
from benchmarks.flight251 import cases
from scenarios.flight251 import ChanceFlight

ARMS = ("D8", "D24")


class ConditionalWorld:
    """One new view per CEM round, preserving undisturbed first endpoints."""

    def __init__(self, env, g):
        self.s = env.s
        self.event = env.event
        self.env = env
        self.g = g
        self.step = 0

    def predict_many(self, states, actions):
        x = self.env.predict_many(states, actions)
        if self.step == 0:
            for a, y in zip(actions, x, strict=True):
                self.g.endpoints[a] = y.copy()
        self.step += 1
        if self.g.rho:
            x[:, 6:9] += self.g.rho**self.step * self.g.previous
        return x


def conditional(env, g, plans, left):
    return scores(ConditionalWorld(env, g), g, plans, left)


def rollout(base, scene, cls, seed, task, arm, *, rounds=ROUNDS, budget=None):
    env = cls(seed, task)
    env.call_budget, seconds = budget or (8000, 3.0)
    population = int(arm[1:])
    last = expected = None
    for step in range(env.limit):
        env.begin()
        start = process_time()
        if not step:
            rng = np.random.default_rng(seed + 4700000)
            g = ChanceFlight(env)
        g.observe(env.s, expected)
        g.endpoints = {}
        # If a reduced budget is supplied, reserve enough calls for a whole
        # population before starting another iteration.
        available = (
            rounds
            if budget is None
            else min(rounds, env.call_budget // (population * (env.limit - step)))
        )
        u, last = optimize(
            env, g, last, rng, population, evaluate=conditional, rounds=available
        )
        expected = g.endpoints[u]
        cpu = process_time() - start
        calls = env.calls - env.steps - env.start_calls
        assert calls <= population * available * (env.limit - step) <= env.call_budget
        row = dict(
            scene=scene,
            seed=seed,
            task=task,
            arm=arm,
            step=step + 1,
            calls=calls,
            cpu=round(cpu, 8),
            cut="",
        )
        if cpu > seconds:
            yield dict(row, cut="cpu")
            return
        env.step(u)
        event = env.event(env.s)
        yield dict(
            row,
            event=event,
            height=round(float(env.s[2]), 6),
            distance=round(float(np.linalg.norm(env.s[:3] - env.goal)), 6),
            action=" ".join(map(str, u)),
            post_hit=int(env.clearance(env.s) <= 0),
        )
        if event:
            return


def design(shard):
    for name, cls, s, t, _ in cases(shard):
        yield name, cls, s, t, ARMS if (s // 2 + int(t == "still")) % 2 else ARMS[::-1]


def run(job):
    folder, shard = job
    runner.run(None, folder, shard, design=design, rollout=rollout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(8) as pool:
        pool.map(run, [(args.folder, i) for i in range(8)])

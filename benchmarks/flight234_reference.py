"""A low-cost, one-shot choice among three feedback laws, without a search graph."""

import argparse
import csv
import sys
from time import process_time

from numpy.linalg import norm

from benchmarks.flight234 import COLUMNS, DESIGNS
from experiments.flight203 import Limited
from scenarios.flight_guidance import RouteGuidance


def choose(env, guidance):
    """Use only the current state and the metered, wind-free prediction API."""
    plans = []
    nominal = guidance.horizons(env.s, env.limit)[0]
    for side in (0, -1, 1):
        h = env.limit if side else nominal
        x = env.s.copy()
        gap = 1.0
        for i in range(h):
            turn = side if i * 4 < h else 0
            u = guidance.control(x, h - i, turn)
            x = env.predict(x, u)
            gap = min(gap, guidance.clearance(x))
            event = env.event(x)
            if event:
                break
        # Prefer reaching the goal sooner, then a safer route. If no predicted
        # success, prefer a nonterminal approach closer to the goal.
        rank = (event, -(i + 1) if event > 0 else -float(norm(x[:3] - env.goal)), gap)
        plans.append((rank, (h, side)))
    return max(plans, key=lambda pair: pair[0])[1]


def shoot(scene, cls, seed, task):
    env = cls(seed, task)
    env.call_budget = 8000
    for step in range(env.limit):
        env.begin()
        start = process_time()
        if not step:
            guidance = RouteGuidance(env)
            horizon, side = choose(env, guidance)
        turn = side if 4 * step < horizon else 0
        u = guidance.control(env.s, max(1, horizon - step), turn)
        cpu = process_time() - start
        calls = env.calls - env.steps - env.start_calls
        assert calls <= (3 * env.limit if step == 0 else 0) and cpu <= 3.0
        env.step(u)
        event = env.event(env.s)
        yield dict(
            scene=scene,
            seed=seed,
            task=task,
            arm="shoot",
            step=env.steps,
            calls=calls,
            cpu=round(cpu, 8),
            cut="",
            event=event,
            height=round(float(env.s[2]), 6),
            distance=round(float(norm(env.s[:3] - env.goal)), 6),
            action=" ".join(map(str, u)),
            post_hit=int(cls is not Limited and env.clearance(env.s) <= 0),
        )
        if event:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    args = ap.parse_args()
    out = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    out.writeheader()
    for scene in args.scenes:
        cls, start, tasks = DESIGNS[scene]
        for seed in range(start, start + 6):
            for task in tasks:
                out.writerows(shoot(scene, cls, seed, task))

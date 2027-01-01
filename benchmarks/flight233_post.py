"""Obstacle transfer and a direct steering reference without NAMP or lookahead."""

import argparse
import csv
import sys
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.flight224 import restore
from benchmarks.flight229 import Check
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight233_summary import ROUTE
from experiments import flight230, flight233
from experiments.flight203 import Limited
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS
from scenarios.flight_guidance import FlightGuidance
from scenarios.flight_post import OffsetMixin, PostMixin

STARTS = ("forward", "still", "cross", "reverse")
SEEDS = range(235101, 235107)


class Post(PostMixin, Limited):
    pass


class Offset(OffsetMixin, Limited):
    pass


def direct(seed, task, scene, bend=False):
    env = scene(seed, task)
    dx, dy = env.goal[:2]
    vx, vy = env.s[6:8]
    # A stronger blind comparator chooses the side of the initial transverse velocity.
    side = 1 if dx * vy >= dy * vx else -1
    policy = FlightGuidance(env)
    for _ in range(env.limit):
        start = process_time()
        left = env.limit - env.steps
        h = left if bend else policy.horizons(env.s, left)[0]
        u = policy.control(env.s, h, side if bend and 4 * env.steps < env.limit else 0)
        cpu = process_time() - start
        env.step(u)
        event = env.event(env.s)
        yield dict(
            seed=seed,
            task=task,
            arm="bend" if bend else "direct",
            step=env.steps,
            calls=0,
            cpu=round(cpu, 8),
            cut="",
            event=event,
            height=round(float(env.s[2]), 6),
            distance=round(float(np.linalg.norm(env.s[:3] - env.goal)), 6),
            action=" ".join(map(str, u)),
            post_hit=int(scene is not Limited and env.clearance(env.s) <= 0),
        )
        if event:
            break


def planned(base, seed, task, arm, scene):
    env = scene(seed, task)
    if arm == "R230":
        p = flight230.make(seed, env, Check)
    else:
        p = flight233.make(seed, env, Check, diverse=arm == "R233-D")
    for r in evaluate(p, base, arm, REPORT + ROUTE):
        r["post_hit"] = int(scene is not Limited and not r["cut"] and env.clearance(env.s) <= 0)
        yield r


def run(root, seed, arm):
    preload()
    if arm in ("direct", "bend"):
        for task in STARTS:
            yield from direct(seed, task, Post, arm == "bend")
        return
    base = restore(root, 226101 + (seed - SEEDS.start) % 2)
    for task in STARTS:
        yield from planned(base, seed, task, arm, Post)


def transfer(root, parity):
    """Keep all parameters fixed on new offset posts and the original open starts."""
    preload()
    base = restore(root, 226101 + parity)
    for seed in range(236101 + parity, 236107, 2):
        for i, task in enumerate(STARTS):
            for arm in ("direct", "bend"):
                yield from direct(seed, task, Offset, arm == "bend")
            order = ("R230", "R233-D")
            for arm in order if (seed + i) % 2 == 0 else order[::-1]:
                yield from planned(base, seed, task, arm, Offset)
    for seed in range(234101 + parity, 234107, 2):
        for task in TASKS:
            yield from planned(base, seed, task, "R233-D", Limited)


def references():
    for start in (233101, 234101):
        for seed in range(start, start + 6):
            for task in TASKS:
                yield from direct(seed, task, Limited)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "--arm",
        choices=(
            "R230",
            "R233",
            "R233-D",
            "direct",
            "bend",
            "open",
            "transfer-a",
            "transfer-b",
        ),
        required=True,
    )
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    seeds = SEEDS if args.seed is None else (args.seed,)
    if args.arm == "open":
        rows = references()
    elif args.arm.startswith("transfer-"):
        rows = transfer(args.root, "ab".index(args.arm[-1]))
    else:
        rows = (r for s in seeds for r in run(args.root, s, args.arm))
    columns = "seed task arm step calls cpu cut event height distance action post_hit".split()
    writer = csv.DictWriter(
        sys.stdout, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()

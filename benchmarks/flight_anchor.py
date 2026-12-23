"""Check the first decision from saved R222 banks, without training or executing."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight222_run import GroupTrace
from experiments import flight222, flight_anchor
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity
from scenarios.flight203 import TASKS


def probe(base, seed, task, arm, make):
    p = make(seed, task, arm, GroupTrace)
    assert _identity(p) == _identity(base) and not p.explore
    p.trace_rows = []
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    e.begin()
    _, decision, _, reason, cpu, _ = decide(e, p, None, None, LIMIT - p.start_cost)
    if reason or cpu + p.start_cost > LIMIT:
        print(seed, task, arm, make.__module__, reason or "cpu")
        return None
    assert 0 < e.calls <= CAP and not e.steps and not p.C.updates
    row = p.trace_rows[0][0]
    live = row["live"]
    if live:
        scores = np.array(row["scores"])[live]
        mass = np.exp((scores - scores.max()) / p.soft_policy.temperature)
        np.testing.assert_allclose(
            np.array(row["weights"])[live], mass / mass.sum(), rtol=0, atol=1e-12
        )
    assert all(r["error"] < 1e-9 for r in p.trace_rows[0])
    return decision.passes[0]["before"], np.array(row["weights"]), decision.action


def initial_values(arm):
    """Read the initial regional estimates for all R222 starts before planning."""
    print("task n negative min mean max")
    for task in TASKS:
        values = []
        for seed in flight222.TEST:
            planner = flight_anchor.make(seed, task, arm)
            env = planner.boundary.env
            before = env.calls
            planner._center_chart()
            view = planner.regions.view(planner.fine_exp)
            point = (0,) * planner.d
            x = view.physical_center(point)
            expected = sum(v * np.exp(-d) for d, v in env.anchor_distances(x))
            value = view.get(point, 0.0)
            assert point not in view and abs(value - expected) < 1e-14
            assert planner.regions.revision == 0 and env.calls == before
            values.append(value)
        print(
            task,
            len(values),
            sum(v < 0 for v in values),
            min(values),
            float(np.mean(values)),
            max(values),
        )


def main(root, arm):
    preload()
    for seed in (222201, 222202):
        base, info = flight222.study.load(root / "training" / arm / stream(seed), arm)
        print(arm, stream(seed), info["c_updates"], info["visits"])
        for task in TASKS:
            old = probe(base, seed, task, arm, flight222.make)
            new = probe(base, seed, task, arm, flight_anchor.make)
            if old is not None and new is not None:
                assert old[0] == 0 and np.isfinite(new[0])
                # Compare just the 17 shared controls, the continuous proposal can change.
                delta = float(np.max(np.abs(new[1][:17] - old[1][:17])))
                print(seed, task, arm, round(new[0], 6), round(delta, 7), int(new[2] != old[2]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--initials", action="store_true")
    ap.add_argument("--arm", choices=flight222.ARMS, default="split")
    args = ap.parse_args()
    if args.initials:
        initial_values(args.arm)
    elif args.root is None:
        ap.error("provide the R222 data directory or use --initials")
    else:
        main(args.root, args.arm)

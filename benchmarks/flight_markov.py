"""Compare full, frozen first decisions on the two R222 exact streams."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight_state import Check
from experiments import flight222, flight_markov, flight_state
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity
from scenarios.flight203 import TASKS, Flight
from scenarios.flight_markov import GroupedMotion


def check_physics():
    """Exercise each permitted reuse condition, with a separate joint oracle."""
    p = flight_markov.make(222201, "forward")
    sim = p.boundary
    sim.env.begin()
    ref = Flight(222201, "forward")
    motion = GroupedMotion(sim)
    stats = Counter()
    rng = np.random.default_rng(222224)
    error = np.zeros(12)
    cells = events = 0
    for _ in range(64):
        x = rng.uniform(-1, 1, 12) * [4.7, 4.7, 1.05, 0.6, 0.6, 1.05, 2.1, 2.1, 1.5, 1, 1, 1]
        actions = rng.uniform(-1, 1, (17, 4))
        for repeat in range(4):
            if repeat == 1:
                x[:3] += rng.uniform(-0.35, 0.35, 3)
            if repeat == 2:
                x[6:9] += rng.uniform(-1, 1, 3)
            if repeat == 3:
                actions[:, 0] = rng.uniform(-1, 1, 17)
            rng.shuffle(actions)
            ids = motion.predict(sim.register(x), actions, stats)
            expected = ref.predict_many(np.broadcast_to(x, (len(actions), 12)), actions)
            actual = np.array([sim._states[k] for k in ids])
            error = np.maximum(error, np.max(abs(actual - expected), axis=0))
            for j, y in zip(ids, expected, strict=True):
                events += int(sim.event(j) != ref.event(y))
                cells += int(sim.point(j) != sim.point(sim.register(y)))
    assert error.max() < 1e-12 and not events and not cells
    assert sim.env.calls == 57 + stats["oracle_samples"] and ref.calls == stats["position_rows"]
    print(
        json.dumps(
            dict(
                max_error=error.tolist(),
                cells_mismatched=cells,
                events_mismatched=events,
                joint_samples=ref.calls,
                grouped=stats,
            )
        )
    )


def probe(base, seed, task, version):
    p = version.make(seed, task, cls=Check)
    assert _identity(p) == _identity(base) and not p.explore and p.c == base.c
    p.trace = []
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    e.begin()
    cold = e.calls
    action, d, _, reason, cpu, _ = decide(e, p, None, None, LIMIT - p.start_cost)
    cost = cpu + p.start_cost
    assert 0 < e.calls <= CAP and e.steps == 0 and not p.C.updates
    row = dict(status=reason or "ok", calls=e.calls, cpu=cost)
    if reason:
        return row, None
    assert cost <= LIMIT and e.calls == cold + p.metrics["oracle_samples"]
    error = max(s[4] for s in p.trace)
    assert error < 1e-9 and len(d.passes) >= p.c.value_iterations
    row.update(
        action=action,
        mass_error=error,
        coarse=max(s[3] for s in p.trace),
        levels=[t["nodes"] for t in d.passes],
        targets=p.metrics["direct_rows"],
    )
    if version is flight_markov:
        m = p.metrics
        assert m["rotation_rows"] + m["group_rechecks"] == m["oracle_samples"]
        assert m["rotation_rows"] + m["rotation_hits"] == m["position_rows"]
        row.update(
            rotations=m["rotation_rows"],
            rechecks=m["group_rechecks"],
            drivers=m["driver_rows"],
            velocities=m["velocity_rows"],
            positions=m["position_rows"],
        )
    return row, d


def main(root):
    preload()
    for seed in (222201, 222202):
        folder = root / "training" / "exact" / stream(seed)
        base, info = flight222.study.load(folder, "exact")
        for i, task in enumerate(TASKS):
            pair = dict(seed=seed, task=task, updates=info["c_updates"], visits=info["visits"])
            decisions = {}
            versions = [("previous", flight_state), ("grouped", flight_markov)]
            if (seed + i) % 2:
                versions.reverse()
            for name, version in versions:
                pair[name], decisions[name] = probe(base, seed, task, version)
            a, b = decisions["previous"], decisions["grouped"]
            if a is not None and b is not None:
                pair["same_action"] = bool(a.action == b.action)
                pair["same_levels"] = pair["previous"]["levels"] == pair["grouped"]["levels"]
                q = {
                    k: np.array(v)
                    for (k, _), v in zip(a.candidates, a.verification["q_vectors"], strict=True)
                }
                r = {
                    k: np.array(v)
                    for (k, _), v in zip(b.candidates, b.verification["q_vectors"], strict=True)
                }
                pair["same_controls"] = q.keys() == r.keys()
                pair["max_common_q_error"] = float(
                    max(np.max(abs(q[k] - r[k])) for k in q.keys() & r.keys())
                )
            print(json.dumps(pair, default=lambda x: x.item()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", help="R222 directory, omit for physics only"
    )
    root = parser.parse_args().root
    if root is None:
        check_physics()
    else:
        main(root)

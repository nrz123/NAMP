"""Paired first decisions and closed-loop flights using frozen R223 streams."""

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np

from benchmarks.flight224 import restore
from experiments import flight226 as api
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import Frozen
from experiments.hover181_warm import preload
from namp.graph import GOAL
from scenarios.flight203 import TASKS

ARMS = {
    "R225": (api.OLD, None),
    "focus12": (api.OLD, api.Focus(support_paths=False, priority_only=False)),
    "budget24": (api.DEEP, None),
    "focus24": (api.DEEP, api.Focus(support_paths=False, priority_only=False)),
    "paths24": (api.DEEP, api.Focus(priority_only=False)),
    "R226": (api.DEEP, api.Focus()),
}
COSTS = (
    "fine_calls",
    "face_calls",
    "continuous_calls",
    "translated_predictions",
    "controls_omitted",
    "control_fallbacks",
    "faces_deferred",
    "face_fallbacks",
    "interfaces",
    "connected_faces",
    "interface_budget_skips",
    "supported_previews",
    "weak_requests_skipped",
)


class Audit(Frozen):
    def _build_levels(self, *args):
        levels, path, rescan = super()._build_levels(*args)
        for g in levels:
            c = self.chain_cache[g, tuple(g.plan_select())]
            assert c["mass_error"] < 1e-9
            assert np.all(g.exp <= self.window.limits)
            for depth, layer in enumerate(c["layers"][1:], 1):
                assert len(layer) <= self.grid_rules.limit(depth)
            record = (
                max(i for i, layer in enumerate(c["layers"]) if sum(layer.values()) >= 0.05),
                len(c["layers"]) - 1,
                c["events"].get(GOAL, 0.0),
            )
            if g.source_exp is None:
                self.fine.append(record)
                for j, mass in c["arrivals"].items():
                    if mass >= 0.05:
                        pos = self.boundary.state(g.groups[j][0])[:3]
                        self.span = max(
                            self.span, float(np.linalg.norm(pos - self.boundary.env.s[:3]))
                        )
            else:
                self.coarse.append(record)
        return levels, path, rescan


def controller(seed, task, base, arm):
    budget, focus = ARMS[arm]
    p = api.make(seed, task, Audit, budget=budget, focus=focus)
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    return p


def measure(p, arm, *, distinct=False, max_draws=None):
    env = p.boundary.env
    p.span, p.fine, p.coarse = 0.0, [], []
    previous = p.metrics.copy()
    d, cut, calls, cpu = api.plan(p)
    stats = p.metrics - previous
    record = dict(
        seed=env.seed,
        task=env.task,
        arm=arm,
        step=env.steps + 1,
        calls=calls,
        cpu=round(cpu, 6),
        cut=cut,
    )
    record.update({k: stats[k] for k in COSTS})
    assert calls <= env.call_budget
    if cut:
        return record
    assert cpu <= env.cpu_budget
    assert not p.explore and not p.C.updates
    assert tuple(env.s) == p.window.origin
    assert all(c.matrix.shape[1] == 15 for c in d.credits)
    assert (
        calls
        == 57 * (not env.steps)
        + sum(stats[k] for k in COSTS[:3])
        + stats["review_calls"]
        + stats["screen_calls"]
        + stats["repair_calls"]
    )
    if distinct:
        assert (
            stats["interfaces"]
            <= stats["interface_draws"]
            <= (max_draws or p.grid_rules.samples) * stats["interfaces"]
        )
    else:
        assert stats["interface_draws"] == p.grid_rules.samples * stats["interfaces"]
    assert len(d.passes) == len(p.fine)
    if not d.passes:
        assert "screen" in d.verification and not d.credits and not p.coarse
    fine, coarse = p.fine or [(0, 0, 0)], p.coarse or [(0, 0, 0)]
    record.update(
        first05=fine[0][0],
        fine05=max(x[0] for x in fine),
        coarse05=max(x[0] for x in coarse),
        fine_raw=max(x[1] for x in fine),
        coarse_raw=max(x[1] for x in coarse),
        fine_goal=int(any(x[2] > 0 for x in fine)),
        coarse_goal=int(any(x[2] > 0 for x in coarse)),
        span05=round(p.span, 6),
        iterations=len(p.fine),
        coarse_graphs=len(p.coarse),
        action=" ".join(f"{z:g}" for z in d.action),
    )
    p.execute(d)
    record.update(
        event=env.event(env.s),
        height=round(float(env.s[2]), 6),
        distance=round(float(np.linalg.norm(env.goal - env.s[:3])), 6),
    )
    return record


def flights(base, seed, task, closed, group):
    if group == "holdout":
        order = ["R225", "R226"]
    elif group == "paired":
        order = ["R225", "focus12", "budget24", "focus24"]
    else:
        order = [group]
    n = (seed + list(TASKS).index(task)) % len(order)
    for arm in order[n:] + order[:n]:
        p = controller(seed, task, base, arm)
        env = p.boundary.env
        steps = env.limit if closed and arm in ("R225", "focus24", "paths24", "R226") else 1
        for _ in range(steps):
            row = measure(p, arm)
            yield row
            if row["cut"] or row["event"]:
                break


def main(root, stream, group):
    preload()
    writer = csv.DictWriter(
        sys.stdout,
        lineterminator="\n",
        fieldnames=[
            "seed",
            "task",
            "arm",
            "step",
            "calls",
            "cpu",
            "cut",
            *COSTS,
            "first05",
            "fine05",
            "coarse05",
            "fine_raw",
            "coarse_raw",
            "fine_goal",
            "coarse_goal",
            "span05",
            "iterations",
            "coarse_graphs",
            "action",
            "event",
            "height",
            "distance",
        ],
    )
    writer.writeheader()
    for parity in [0, 1] if stream == "both" else [int(stream == "b")]:
        base = restore(root, 226101 + parity)
        gc.collect()
        for start in (226107,) if group == "holdout" else (226101, 226103, 226105):
            for task in TASKS:
                for rec in flights(
                    base, start + parity, task, start in (226101, 226107), group
                ):
                    writer.writerow(rec)
                    sys.stdout.flush()
        del base
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--stream", choices=("a", "b", "both"), default="both")
    ap.add_argument(
        "--group", choices=("paired", "paths24", "R226", "holdout"), default="paired"
    )
    args = ap.parse_args()
    main(args.root, args.stream, args.group)

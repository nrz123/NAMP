"""Frozen integration checks using the two R223 factors checkpoints. No training."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from experiments.flight207_shadow import PrivateNodes
from experiments.flight224 import make
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover180 import read
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.graph import DEAD
from namp.training import _digest, _identity, _restore
from scenarios.flight203 import TASKS


class Audit(Frozen):
    def _build_levels(self, previous, credits, alternative_level):
        levels, path, rescan = super()._build_levels(previous, credits, alternative_level)

        def depth(g):
            z = self.chain_cache[g, tuple(g.plan_select())]
            return max(i for i, layer in enumerate(z["layers"]) if sum(layer.values()) >= 0.05)

        self.depths.append([depth(g) for g in levels])
        return levels, path, rescan


def restore(root, seed):
    folder = root / "followup" / "factors" / stream(seed)
    state = read(folder / "learned.json.gz")
    info = read(folder / "training.json.gz")["end"]
    assert _digest(state) == info["state_sha256"]
    p = make(seed, "near")
    _restore(p, state, _identity(p))
    assert p.C.embed.in_features == 15 and len(p.tree) == info["contexts"]
    return p


def check(p):
    grid = p.boundary.frame
    env = p.boundary.env
    e0 = env.feat(env.s).copy()
    old = p.metrics.copy()
    p.depths = []
    cold = p.start_cost if not env.steps else 0.0
    env.begin()
    _, d, _, reason, cpu, _ = decide(env, p, None, None, LIMIT - cold)
    calls = env.calls - env.steps - env.start_calls
    result = dict(
        seed=env.seed,
        task=env.task,
        step=env.steps + 1,
        cpu=cpu + cold,
        calls=calls,
        cut=reason,
    )
    assert 0 <= calls <= CAP
    if reason:
        return result
    assert (
        0 < cpu + cold <= LIMIT
        and p.metrics["oracle_samples"] - old["oracle_samples"] + 57 * (not env.steps) == calls
    )
    assert tuple(e0) == p.window.origin and p.boundary.frame is grid
    assert not p.C.updates and not p.explore
    assert all(c.matrix.shape[1] == 15 for c in d.credits)
    for (g, _), chain in p.chain_cache.items():
        assert chain["mass_error"] < 1e-9
        assert np.all(g.exp <= p.window.limits)
        assert g.points[g.root] == p.window.project(p.boundary.point(d.root), g.exp)
        for depth, layer in enumerate(chain["layers"][1:], 1):
            assert len(layer) <= p.grid_rules.limit(depth)
        for rows in g.rows:
            for r in rows:
                if r.action[0] == "face":
                    _, axis, sign, n, m = r.action
                    assert m == p.grid_rules.samples and n <= m
                    assert abs(1 - r.prob.get((DEAD, 1), 0) - n / m) < 1e-12
    result.update(
        first_fine05=p.depths[0][0],
        max_fine05=max(z[0] for z in p.depths),
        max_coarse05=max((d for z in p.depths for d in z[1:]), default=None),
        budget_skips=p.metrics["interface_budget_skips"] - old["interface_budget_skips"],
        fine_depth=max(k["depths"][0] for k in d.passes),
        coarse_depth=max((depth for k in d.passes for depth in k["depths"][1:]), default=None),
        contacts=p.metrics["connected_faces"] - old["connected_faces"],
        tested=p.metrics["interfaces"] - old["interfaces"],
        values=p.metrics["value_input_rows"] - old["value_input_rows"],
    )
    revision = p.regions.revision
    p.execute(d)
    assert p.boundary.frame is grid and p.regions.revision == revision
    return result


def main(root):
    preload()
    for seed in (224101, 224102):
        base = restore(root, seed)
        gc.collect()
        for task in TASKS:
            p = make(seed, task, Audit)
            p.tree = PrivateNodes(base.tree)
            p.legacy = base.legacy
            p.C.restore_weights(base.C.checkpoint_weights())
            p.branch = base.branch + 1
            p.successful_directions = [a.copy() for a in base.successful_directions]
            frame = p.boundary.frame
            for _ in range(3 if task == "near" else 1):
                assert p.boundary.frame is frame
                row = check(p)
                print(json.dumps(row), flush=True)
                if row["cut"] or p.boundary.env.event(p.boundary.env.s):
                    break
        del p, base
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)

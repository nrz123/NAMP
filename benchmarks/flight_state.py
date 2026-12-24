"""First-decision checks with frozen R222 parameters. No real actions or updates."""

import argparse
from collections import Counter
from math import isclose
from pathlib import Path

from experiments import flight222, flight_state
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity
from scenarios.flight203 import TASKS


class Check(Frozen):
    def _build_levels(self, *args, **kwargs):
        levels, path, rescan = super()._build_levels(*args, **kwargs)
        graph = levels[0]
        cells = Counter(graph.regions.center(k) for k in graph.points)
        error = max(z["mass_error"] for z in self.chain_cache.values())
        self.trace.append((graph.n, len(cells), max(cells.values()), len(path), error))
        return levels, path, rescan


def probe(base, seed, task, arm):
    p = flight_state.make(seed, task, arm, Check)
    assert _identity(p) == _identity(base) and not p.explore
    p.trace = []
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    e.begin()
    _, d, _, reason, cpu, _ = decide(e, p, None, None, LIMIT - p.start_cost)
    cpu += p.start_cost
    if reason or cpu > LIMIT:
        print(seed, task, reason or "cpu", e.calls, round(cpu, 4), flush=True)
        return False
    assert 0 < e.calls <= CAP and e.steps == 0 and not p.C.updates
    error = max(s[4] for s in p.trace)
    assert error < 1e-9
    assert len(d.passes) >= p.c.value_iterations
    for step in d.passes:
        for key in ("before", "after"):
            assert isclose(sum(step[key + "_vector"]), step[key], abs_tol=1e-10)
    vectors = d.verification["q_vectors"]
    view = p.regions.view(p.fine_exp)
    for i, ((action, score), (loss, gain)) in enumerate(
        zip(d.candidates, vectors, strict=True)
    ):
        assert loss <= 0 <= gain
        std = d.verification["risk"]["std"][i]
        h = p.root_predictions[action]
        missing = not p.boundary.event(h) and p.boundary.node(h) not in view
        check = loss + gain - p.c.risk_weight * std - p.layer_decay * missing
        assert isclose(score, check, abs_tol=1e-10)
    print(
        seed,
        task,
        "ok",
        e.calls,
        round(cpu, 4),
        *p.trace[0][:3],
        max(s[3] for s in p.trace),
        error,
        flush=True,
    )
    return True


def main(root, arm):
    preload()
    completed = 0
    print("seed task status calls cpu states cells max_in_cell coarse_levels max_mass_error")
    for seed in (222201, 222202):
        folder = root / "training" / arm / stream(seed)
        base, info = flight222.study.load(folder, arm)
        print(arm, stream(seed), info["c_updates"], info["visits"])
        for task in TASKS:
            completed += int(probe(base, seed, task, arm))
    print("completed", completed, "of", 2 * len(TASKS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=flight222.ARMS, default="exact")
    args = parser.parse_args()
    main(args.root, args.arm)

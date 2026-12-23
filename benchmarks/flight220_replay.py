"""Check exact replays and time three fixed position coarsenings, without flight feedback."""

import gc
import json
from collections import Counter
from statistics import median
from time import process_time

import numpy as np

from experiments import flight220
from experiments.flight_training import CAP, Frozen
from experiments.hover181_warm import preload
from namp import fine
from namp.abstraction import abstract_model
from namp.diffusion import diffuse
from namp.dynamics import TranslationCache
from namp.regression import coarse_to_fine


def translations():
    p = flight220.make(218208, "forward", cls=Frozen)
    sim = p.boundary
    e = sim.env
    e.begin()
    rng = np.random.default_rng(220)
    stats = Counter()
    bank = TranslationCache(sim, (0, 1, 2))
    for _ in range(32):
        x = e.s.copy()
        x[3:] += rng.uniform(-0.5, 0.5, 9)
        x[:3] = rng.uniform(-1, 1, 3)
        bank.predict(sim.register(x), p.actions, stats)
        x[:3] = rng.uniform([-4.8, -4.8, -1], [4.8, 4.8, 1])
        h = sim.register(x)
        targets = bank.predict(h, p.actions, stats)
        reference = sim.transition_batch([h], p.actions)
        # FineDynamics indexes physical state vectors by their raw bytes.
        assert reference == targets
        assert all(
            sim.event(a) == sim.event(b) and sim.point(a) == sim.point(b)
            for a, b in zip(targets, reference, strict=True)
        )
    assert stats["translated_predictions"] == 32 * len(p.actions)
    assert e.steps == 0 and e.calls <= CAP
    return {"seed": 220, "matched": stats["translated_predictions"], "mismatches": 0}


def timed(arm):
    p = flight220.make(218208, "forward", arm, cls=Frozen)
    sim = p.boundary
    sim.env.begin()
    p._center_chart()
    p.regions.start_queries()
    p.plan_root = sim.root()
    p.memory.begin()
    p.increment = p.updates_factory()
    start = process_time()
    _, graph, chain = fine.build(p, p.plan_root)
    graphs = [graph]
    log = []
    for depth in (1, 2, 3):
        exp = (depth,) + (0,) * 11
        graph = abstract_model(p, graph.law_view(chain["selected"]), exp)
        graphs.append(graph)
        chain = diffuse(p, graph)
        log.append(sim.env.calls)
    coarse_to_fine(p, graphs)
    elapsed = process_time() - start
    assert sim.env.calls <= CAP and sim.env.steps == 0
    assert p.metrics["complete_iterations"] == 1
    return p, dict(cpu=elapsed, calls=log, translated=p.metrics["translated_predictions"])


def main():
    preload()
    results = dict(physical=translations(), repetitions=[])
    gc.disable()
    for step in range(9):
        gc.collect()
        plans, records = {}, {}
        for arm in ("off", "coarse") if step % 2 == 0 else ("coarse", "off"):
            plans[arm], records[arm] = timed(arm)
        a, b = plans["off"], plans["coarse"]
        assert a.increment.targets == b.increment.targets
        assert a.boundary._identities == b.boundary._identities
        assert a.increment.laws == b.increment.laws
        assert a.boundary.env.calls - b.boundary.env.calls == records["coarse"]["translated"]
        if step:
            results["repetitions"].append(records)
        else:
            results["matched_state_actions"] = len(a.increment.targets)
            results["matched_laws"] = len(a.increment.laws)
        del a, b, plans
    data = results["repetitions"]
    times = {k: median(row[k]["cpu"] for row in data) for k in ("off", "coarse")}
    results["median_seconds"] = times
    results["saved_cpu_fraction"] = 1 - times["coarse"] / times["off"]
    results["saved_calls_fraction"] = (
        1 - data[0]["coarse"]["calls"][-1] / data[0]["off"]["calls"][-1]
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

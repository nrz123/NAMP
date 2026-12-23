"""Check R219 in closed loop on four previously studied R218 starts, without training."""

import gc
import json

from experiments import flight218, flight219
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity


def check(seed, task, base, info):
    p = flight219.make(seed, task, cls=Frozen)
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    steps = []
    stop = None
    while e.steps < e.limit and not e.event(e.s):
        e.begin()
        cold = p.start_cost if not e.steps else 0
        before = p.metrics.copy()
        _, d, _, stop, cpu, _ = decide(e, p, None, None, LIMIT - cold)
        calls = e.calls - e.steps - e.start_calls
        assert 0 <= calls <= CAP
        row = dict(step=e.steps + 1, calls=calls, cpu=cpu + cold, stop=stop)
        steps.append(row)
        if stop:
            break
        assert 0 < calls and cpu + cold <= LIMIT
        assert all(max(r["nodes"]) <= p.c.budget_cap for r in d.passes)
        assert p.metrics["interpolated_points_built"] == 0
        delta = p.metrics - before
        row.update(
            action=d.action,
            nodes=[r["nodes"] for r in d.passes],
            leaves=delta["geometry_leaves"],
            off_chain=delta["off_chain_leaves"],
            parents=delta["geometry_groups"],
            sources=delta["geometry_sources"],
            actions=delta["geometry_actions"],
            removed=delta["removed_self_loops"],
            partial=delta["partial_self_loops"],
            all_stopped=delta["stopped_groups"],
            frontier=delta["recursive_frontier"],
            extra=delta["recursive_extra"],
            reused=delta["geometry_group_hits"],
        )
        assert row["sources"] == row["actions"] + row["removed"]
        assert row["partial"] <= row["actions"]
        p.execute(d)
    assert not p.C.updates
    return dict(
        seed=seed,
        task=task,
        source=info["state_sha256"],
        executed=e.steps,
        event=int(e.event(e.s)),
        stop=stop,
        decisions=steps,
    )


def main():
    gc.disable()
    preload()
    for seed in (218203, 218208):
        base, info = flight218.study.load(flight219.SOURCE / stream(seed), "A")
        for task in ("forward", "reverse"):
            gc.collect()
            print(json.dumps(check(seed, task, base, info)), flush=True)
        del base
        gc.collect()


if __name__ == "__main__":
    main()

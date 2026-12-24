"""Frozen full first decisions. Record timeouts separately from completed pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.flight_state import Check
from experiments import flight222, flight_factors, flight_markov
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity
from scenarios.flight203 import TASKS


def verify_transport():
    """Compare every layer under exactly the same policy, outside timing runs."""
    from collections import Counter
    from unittest.mock import patch

    from namp import factor_transport
    from namp.conditional import GroupFrontier
    from namp.diffusion import ForwardChain

    stats = Counter()

    class Audit(factor_transport.FactorFrontier):
        def __init__(self, graph, chain):
            super().__init__(graph, chain)
            # Isolate the reference event, witness and statistics ledgers.
            check = ForwardChain(graph.root)
            check.mass = chain.mass.copy()
            with patch.object(graph, "group_stats", Counter()):
                original = GroupFrontier(graph, check, graph.plan_select())
            direct = dict(zip(original.targets, original.mass, strict=True))
            separate = dict(zip(self.targets, self.mass, strict=True))
            stats["fine" if graph.source_exp is None else "coarse"] += 1
            stats["targets"] += len(separate)
            stats["extra"] += len(separate.keys() - direct.keys())
            stats["missing"] += len(direct.keys() - separate.keys())
            for key in separate.keys() | direct.keys():
                error = abs(separate.get(key, 0) - direct.get(key, 0))
                stats["max_error"] = max(stats["max_error"], float(error))

    with patch.object(factor_transport, "FactorFrontier", Audit):
        for seed, task in [(222201, "near"), (222201, "middle"), (222202, "reverse")]:
            p = flight_factors.make(seed, task)
            for _ in range(2 if task == "near" else 1):
                p.boundary.env.begin()
                p.execute(p.plan())
    assert not stats["extra"] and not stats["missing"] and stats["max_error"] < 1e-12
    print(json.dumps(stats))


def probe(base, seed, task, version):
    p = version.make(seed, task, cls=Check)
    assert _identity(p) == _identity(base) and p.c == base.c and not p.explore
    p.trace = []
    old = base.C.checkpoint_weights()
    p.C.restore_weights(old)
    for key, v in p.C.checkpoint_weights().items():
        np.testing.assert_array_equal(v[:13] if key == "embed" else v, old[key])
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    env = p.boundary.env
    env.begin()
    cold = env.calls
    action, d, _, reason, cpu, _ = decide(env, p, None, None, LIMIT - p.start_cost)
    cost = cpu + p.start_cost
    assert 0 < env.calls <= CAP and env.steps == 0 and not p.C.updates
    row = dict(status=reason or "ok", calls=env.calls, cpu=cost)
    if reason:
        return row
    stats = p.metrics
    assert cost <= LIMIT and env.calls == cold + stats["oracle_samples"]
    error = max(s[4] for s in p.trace)
    assert error < 1e-9 and len(d.passes) >= p.c.value_iterations
    row.update(
        action=action,
        levels=[t["nodes"] for t in d.passes],
        coarse=max(s[3] for s in p.trace),
        mass_error=error,
        registered=len(p.boundary._states),
        rows=stats["direct_rows"],
        positions=stats["position_rows"],
        width=p.C.embed.in_features,
        layers=stats["factor_frontiers"],
        decisions=len(d.credits),
    )
    if version is flight_factors:
        assert stats["deferred_witnesses"] == stats["position_rows"]
        for credit in d.credits:
            matrix = credit.matrix.toarray()
            n = len(credit.features.entries)
            assert matrix.shape[1] == 15 and not matrix[n:, -2:].any()
            assert (matrix[:n, -2] <= 0).all() and (matrix[:n, -1] >= 0).all()
        row.update(
            vertices=[stats[k + "_vertices"] for k in "xvr"],
            edges=[stats[k + "_edges"] for k in "xvr"],
            routes=stats["conditional_routes"],
            linked=stats["linked_targets"],
            c_rows=stats["value_input_rows"],
        )
    return row


def main(root):
    preload()
    for seed in (222201, 222202):
        base, info = flight222.study.load(root / "training" / "exact" / stream(seed), "exact")
        for j, task in enumerate(TASKS):
            pair = dict(seed=seed, task=task, updates=info["c_updates"], visits=info["visits"])
            versions = [("previous", flight_markov), ("factors", flight_factors)]
            if (seed + j) % 2:
                versions.reverse()
            for name, version in versions:
                pair[name] = probe(base, seed, task, version)
            a, b = pair["previous"], pair["factors"]
            if a["status"] == b["status"] == "ok":
                pair["same_action"] = bool(a["action"] == b["action"])
                pair["same_levels"] = a["levels"] == b["levels"]
            print(json.dumps(pair, default=lambda x: x.item()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", help="R222 directory, omit to check transport only"
    )
    root = parser.parse_args().root
    if root is None:
        verify_transport()
    else:
        main(root)

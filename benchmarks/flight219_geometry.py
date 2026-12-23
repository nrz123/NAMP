"""Exercise three adjacent coarse levels on MuJoCo with a fixed diagnostic path."""

import json
from itertools import product

from experiments.flight219 import make
from experiments.flight_training import CAP, Frozen
from namp import fine
from namp.abstraction import abstract_model
from namp.diffusion import diffuse
from namp.recursive import _center_handle
from namp.regression import coarse_to_fine


def check():
    # Isolate the transition operator. This is not an online direction choice.
    p = make(218208, "forward", cls=Frozen)
    p._center_chart()
    p.regions.start_queries()
    p.plan_root = p.boundary.root()
    p.memory.begin()
    p.increment = p.updates_factory()
    sim = p.boundary
    sim.env.begin()
    _, graph, chain = fine.build(p, p.plan_root)
    graphs = [graph]
    report = []
    for depth in (1, 2, 3):
        exp = (depth,) + (0,) * 11
        graph = abstract_model(p, graph.law_view(chain["selected"]), exp)
        graphs.append(graph)
        chain = diffuse(p, graph)
        assert chain["mass_error"] < 1e-9
        root = graph.points[graph.root]
        assert root == (0,) * 12
        assert graph.groups[graph.root] == ((-1,) + root[1:], root)
        leaves = {root}
        for i in range(depth, 0, -1):
            leaves = {
                c for point in leaves for c in p.increment.groups[((i,) + root[1:], point)][0]
            }
        expected = set(product(range(1 - 2**depth, 1), *([range(1)] * 11)))
        assert leaves == expected
        for cell in leaves:
            assert (p.fine_exp, cell) in p.increment.laws
            handle = _center_handle(sim, cell)
            assert all((handle, a) in p.increment.targets for a in p.actions)
        assert not any(r.inferred for rows in graph.rows for r in rows)
        report.append(
            dict(
                exponent=depth,
                root_actions=len(graph.rows[graph.root]),
                root_leaf_x=sorted(x[0] for x in leaves),
                root_off_chain=sum(pt not in graphs[0].point_ix for pt in leaves),
                nodes=graph.n,
                mass_error=chain["mass_error"],
                calls=sim.env.calls,
            )
        )
    coarse_to_fine(p, graphs)
    assert p.metrics["complete_iterations"] == 1
    assert sim.env.steps == 0 and sim.env.calls <= CAP
    assert p.metrics["interpolated_points_built"] == 0
    return dict(
        seed=sim.env.seed,
        task=sim.env.task,
        fixed_axis=0,
        levels=report,
        unique_leaf_evaluations=p.metrics["geometry_leaves"],
        off_chain=p.metrics["off_chain_leaves"],
        reused_groups=p.metrics["geometry_group_hits"],
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

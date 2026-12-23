"""Exercise three adjacent coarse levels on MuJoCo with a fixed diagnostic path."""

import json
from collections import Counter
from itertools import product

from experiments.flight219 import make
from experiments.flight_training import CAP, Frozen
from namp import fine
from namp.abstraction import Projection, abstract_model
from namp.diffusion import diffuse
from namp.graph import DEAD, LawView, event_of
from namp.recursive import _center_handle
from namp.regression import coarse_to_fine


def audit_projection(updates):
    """Compare unpruned projected rows to independent endpoint projections."""
    counts = Counter()
    mass = Counter()
    for (exp, point), (children, rows) in updates.groups.items():
        old = updates.finer_exp[exp]
        laws = tuple(updates.laws[old, child] for child in children)
        projection = Projection(LawView(old, children, laws, 0), exp, updates.grid)
        survivors = {row.action[1]: row for row in rows}
        assert len(survivors) == len(rows)
        for i, (child, law) in enumerate(zip(children, laws, strict=True)):
            assert projection.mapped[i] == point
            expected = projection.law(i, law.prob)
            if all(label == DEAD for label, _ in expected):
                assert child not in survivors
            else:
                actual = survivors[child].law
                assert actual.keys() == expected.keys()
                assert all(abs(actual[k] - v) < 1e-12 for k, v in expected.items())
            categories = set()
            for (label, _), prob in law.prob.items():
                event = event_of(label)
                if event == DEAD:
                    key = "inherited_stop"
                elif event is not None:
                    key = "other_event"
                else:
                    delta = projection.label(i, label)[1]
                    if not any(delta):
                        key = "new_self_loop"
                    elif not any(delta[:3]):
                        key = "same_position_changed_other_axes"
                    else:
                        key = "position_changed"
                mass[key] += prob
                categories.add(key)
            counts.update(categories)
    total = sum(len(children) for children, _ in updates.groups.values())
    assert abs(sum(mass.values()) - total) < 1e-9
    return dict(
        sources=total,
        rows_with_branch=dict(counts),
        mean_mass_per_source={key: value / total for key, value in mass.items()},
    )


def check(*, translation_axes=(), translation_scope="all"):
    # Isolate the transition operator. This is not an online direction choice.
    p = make(
        218208,
        "forward",
        cls=Frozen,
        translation_axes=translation_axes,
        translation_scope=translation_scope,
    )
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
        assert p.increment.groups[exp, root][0] == ((-1,) + root[1:], root)
        for i, rows in enumerate(graph.rows):
            if graph.dead(i):
                assert not graph.groups[i] and rows[0].action[0] == "stopped"
                continue
            for row in rows:
                assert not row.stopped
                assert not any(event_of(k) is None and not any(k[1]) for k, _ in row.prob)
                assert not row.coefficient.get(DEAD, 0.0)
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
                root_sources=len(p.increment.groups[exp, root][0]),
                root_actions=len(graph.groups[graph.root]),
                sources=sum(
                    len(p.increment.groups[exp, pt][0])
                    for pt in graph.points
                    if (exp, pt) in p.increment.groups
                ),
                active=sum(map(len, graph.groups)),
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
        sources=p.metrics["geometry_sources"],
        active=p.metrics["geometry_actions"],
        removed=p.metrics["removed_self_loops"],
        partial=p.metrics["partial_self_loops"],
        all_stopped=p.metrics["stopped_groups"],
        projection=audit_projection(p.increment),
        **({"translated": p.metrics["translated_predictions"]} if translation_axes else {}),
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

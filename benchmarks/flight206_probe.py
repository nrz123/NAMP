"""One real nonzero displacement, with and without a real projected stay at its target."""

from copy import copy
from dataclasses import replace

import numpy as np

from benchmarks.flight206_paths import AXES, forward, simulate
from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight206_run import CAPS, recover
from namp.abstraction import abstract_model
from namp.coordinates import FineFrame, nearest_vertex, project, shift
from namp.diffusion import diffuse
from namp.graph import DEAD, LawRow, LawView, event_of, move

LOW = (0,) * 12
HIGH = (1,) * 12


def projected(pt):
    return project(pt, LOW, HIGH)


def isolate(p, edges, budget, restore):
    """Call the actual discrete graph builder. No rollout, fitting or anchors added."""
    p.c = replace(p.c, interp_budget=budget)
    p.chain_cache.clear()
    p.memory.begin()
    p.increment = p.updates_factory()
    p.increment.begin()
    p.regions.start_queries()
    rows = []
    for src, dst in edges:
        law = {(move(src, dst), 1): 1.0}
        rows.append(LawRow(0, law, law, frozenset()))
    v = LawView(LOW, tuple(a for a, b in edges), tuple(rows), 0)
    graph = (recover if restore else abstract_model)(p, v, HIGH)
    z = diffuse(p, graph)
    root = graph.points[graph.root]
    code = graph.regions.anchor(root) or 0
    known = []
    emitted = []
    stop = "depth"
    if code:
        stop = "root"
    else:
        for layer in z["paths"]:
            assert len(layer) == 1
            i = layer[0]
            row = graph.rows[i][z["selected"][i]]
            ((lab, h),) = row.prob
            if lab == DEAD:
                stop = "dead"
                break
            assert event_of(lab) is None and h == 1
            dst = shift(graph.points[i], lab[1])
            status = graph.regions.anchor(dst) or 0
            emitted.append((dst, int(status), row.inferred))
            if status:
                stop = "goal" if status == 1 else "failure"
                break
            if dst not in graph.point_ix:
                stop = "outside"
                break
            known.append(dst)
    count = sum(not group for group in graph.groups)
    restored = len(getattr(graph, "restored", []))
    assert count + restored <= budget
    return dict(
        root=root,
        root_code=int(code),
        modeled=known,
        emitted=emitted,
        restored=restored,
        inserted=count,
        stop=stop,
        expanded=0 if code else len(z["paths"]),
    )


def synthetic():
    """Only x varies. End far from all regional boundaries throughout this check."""

    def x(i):
        return (i,) + LOW[1:]

    p = setup(Limited(206201, "farther"))
    p.boundary.frame = FineFrame([0.1] * 12, LOW)
    rows = []
    for budget in CAPS:
        for case, pairs, rule in (
            ("single", [(0, 1)], False),
            ("stay", [(0, 1), (1, 2)], False),
            ("recovered", [(0, 1), (1, 2)], True),
            ("no_donor", [(1, 2)], True),
        ):
            z = isolate(p, [(x(a), x(b)) for a, b in pairs], budget, rule)
            n = (
                min(p.c.depth, budget + 1)
                if case in ("single", "recovered")
                else int(case == "stay")
            )
            assert len(z["emitted"]) == n
            assert all(y == x(j + 1) for j, (y, _, _) in enumerate(z["emitted"]))
            assert z["restored"] == int(case == "recovered")
            rows.append(
                dict(
                    case=case,
                    cap=budget,
                    restored=z["restored"],
                    inserted=z["inserted"],
                    expanded=z["expanded"],
                    predictions=n,
                    modeled=len(z["modeled"]),
                    stop=z["stop"],
                    physical_grid_span=n * 2,
                )
            )
    return rows


def example(e, frame, fine):
    """Replay the first fine modal sequence without wind; retain only the first crossing."""
    s = e.s.copy()
    for t, (dest, code, _, a, _) in enumerate(fine["modal"]):
        if dest is None or code:
            break
        y = np.asarray(e.transition(s, a))
        if e.event(y):
            break
        x1 = nearest_vertex(frame.local(s))
        x2 = nearest_vertex(frame.local(y))
        if projected(x1) != projected(x2):
            # One more step at the same command is used only to define the stay subcohort.
            z = np.asarray(e.transition(y, a))
            x3 = nearest_vertex(frame.local(z))
            same = not e.event(z) and projected(x2) == projected(x3)
            return s.copy(), t, a, x1, x2, x3 if same else None
        s = y


def probe(e, frame, fine):
    rec = example(e, frame, fine)
    if not rec:
        return []
    start, t, command, x, y, z = rec
    axis, sign = forward(e)
    sim = copy(e)
    sim.s = start
    sim.wind = e.wind[t:]
    sim.limit = e.limit - t
    p = setup(Limited(e.seed, e.task))
    assert np.array_equal(p.boundary.frame.h, frame.h) and np.array_equal(
        p.boundary.frame.origin, frame.origin
    )
    variants = [("single", [(x, y)], False)]
    if z is not None:
        variants.extend(
            [("stay", [(x, y), (y, z)], False), ("recovered", [(x, y), (y, z)], True)]
        )
    rows = []
    for b in CAPS:
        for case, pairs, restore in variants:
            g = isolate(p, pairs, b, restore)
            origin = projected(x)
            d = np.subtract(projected(y), origin)
            for k, (dst, ev, inf) in enumerate(g["emitted"], 1):
                assert tuple(origin + k * d) == dst and inf == (k > 1)
            modal = [[dst, ev, 1.0, command, inf] for dst, ev, inf in g["emitted"]]
            path = dict(root=origin, exp=[LOW, HIGH], modal=modal)
            result = list(simulate(sim, frame, path))
            spans = dict.fromkeys(AXES, 0)
            prefix = dict.fromkeys(AXES, 0)
            progress = dict.fromkeys(AXES, 0.0)
            for i, (_, clock, _, hits, _, _, advance, event, *_) in enumerate(result):
                for name, hit in zip(AXES, hits):
                    if hit and prefix[name] == i:
                        spans[name] = clock
                        prefix[name] += 1
                        if event != -1:
                            progress[name] = max(progress[name], advance)
            unit = 2 * frame.h[axis]
            nonfailure = sum(ev != -1 for _, ev, _ in g["emitted"])
            alive = not g["root_code"] and not p.regions.view(HIGH).anchor(projected(y))
            rows.append(
                dict(
                    seed=e.seed,
                    task=e.task,
                    case=case,
                    cap=b,
                    step=t,
                    stay=int(z is not None),
                    axis_delta=int(sign * d[axis]),
                    axis_stride_m=unit * sign * d[axis],
                    axis_predicted_m=max(0.0, unit * sign * d[axis] * nonfailure),
                    **{k + "_m": v for k, v in progress.items()},
                    root_code=g["root_code"],
                    alive=int(alive),
                    stop=g["stop"],
                    inserted=g["inserted"],
                    restored=g["restored"],
                    expanded=g["expanded"],
                    modeled=len(g["modeled"]),
                    predicted=len(modal),
                    attempts=len(result),
                    **{k + "_hops": v for k, v in prefix.items()},
                    **{k + "_steps": v for k, v in spans.items()},
                )
            )
    return rows

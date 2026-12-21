"""Instrumented first decision, off the CPU clock. No closed-loop reward enters the trace."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time_ns
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover180_run import Meter, pack
from experiments.hover182 import meter
from experiments.hover184 import describe
from namp import abstraction, fine
from namp.training import training_session


def regional_pack(g, z):
    result = pack(g, z)
    # A regional failure at a lattice center absorbs an otherwise ordinary edge.
    # A root absorbed before any transition has no command to replay.
    if g.regions.anchor(g.points[g.root]) is not None:
        result["rows"] = []
    for _, _, edges in result["rows"]:
        for edge in edges:
            point, code, _ = edge
            if point is not None and code == 0 and g.regions.anchor(point) == -1.0:
                edge[1] = -1
    return result


def trace(c, arm):
    e = Meter(c)
    p, meta = trial.setup(e, "auto")
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=trial.snapshot(trial.stream(c))) as (
            info,
            _,
        ),
    ):
        assert info["loaded"] and not p.explore
        p.branch += 1
        counts = Counter()
        graphs = []
        interpolate = abstraction._interpolate
        fit_module, fit_name = fine, "_fit_control"
        if getattr(p, "engine", None) == "fast":
            from namp import matrix

            fit_module, fit_name = matrix, "projected_control"
        fit = getattr(fit_module, fit_name)

        def infer(pp, g, target, selected):
            counts["covered" if target in g.store else "missing"] += 1
            start = process_time_ns()
            try:
                return interpolate(pp, g, target, selected)
            finally:
                counts["interp_ns"] += process_time_ns() - start

        def propose(*args):
            counts["solves"] += 1
            start = process_time_ns()
            try:
                return fit(*args)
            finally:
                counts["fit_ns"] += process_time_ns() - start

        def record(levels, g, phase):
            if phase != "begin":
                return
            if g is levels[-1]:
                graph_set = {graph: z for (graph, _), z in p.chain_cache.items()}
                assert len(graph_set) == len(p.chain_cache)
                graphs.append([regional_pack(graph, graph_set[graph]) for graph in levels])
                root = levels[0]
                for i, rows in enumerate(root.rows):
                    counts["root_extra" if i == 0 else "other_extra"] += sum(
                        r.action not in p.actions for r in rows
                    )

        p.observe_backup = record
        with (
            patch.object(abstraction, "_interpolate", infer),
            patch.object(fit_module, fit_name, propose),
            meter() as audit,
        ):
            a, d, _, stop, _, _ = trial.decide(e, p, None, None, None)
        assert not e.steps
        assert counts["covered"] + counts["missing"] == p.metrics["interpolated_points_built"]
        if not stop:
            assert len(graphs) == len(d.passes)
            assert counts["solves"] == len(p.fit_cache)
        return dict(
            case=c,
            arm=arm,
            source=info["before"]["state_sha256"],
            **meta,
            action=a,
            stop=stop,
            work=audit[0],
            calls=e.calls,
            counts=counts,
            graphs=graphs if d else [],
            details=describe(p, d) if d else {},
            candidates=d.candidates if d else [],
            paths=[w["path"] for w in d.passes] if d else [],
        )

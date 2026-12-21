"""Off-clock first-decision probes, matched against the timed decision digests."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover184_trace
from experiments.horizon_audit import law
from experiments.hover180 import read
from experiments.hover181_warm import preload
from experiments.hover192 import CASES, run
from namp import fine, policy, regression
from namp.training import _save

TRACED = ("full", "fine", "split", "center", "rotate", "second", "fixed")


def snapshot(planner, g):
    missing = policy.root_missing(g)
    q, _ = planner._root_scores(g, missing)
    view = g.regions
    keys = [planner.boundary.point(planner.root_predictions[a]) for a in planner.actions]
    records = [view.lookup(k) for k in keys]
    return dict(
        q=q[:17],
        missing=missing[:17],
        revision=view.field.revision,
        hit=[item.revision if item is not None else -1 for item in records],
    )


def trace(c, arm):
    pack = hover184_trace.regional_pack

    def capture(g, chain):
        z = pack(g, chain)
        if arm in ("full", "fixed"):
            # Selected transitions of all represented sources, including points
            # never reached because of the anchor mask. Does not extend the graph.
            z["locked"] = [law(g, i, g.rows[i][j]) for i, j in enumerate(chain["selected"])]
        return z

    original, build = regression.coarse_to_fine, fine.build
    rows = []

    def begin(p, root):
        graph = build(p, root)
        rows.append(dict(start_calls=p.boundary.env.calls, stages=[]))
        return graph

    def wrap(p, levels):
        row = rows[-1]
        observe = p.observe_backup

        def probe(gs, g, phase):
            observe(gs, g, phase)
            if phase == "begin":
                row["stages"].append(snapshot(p, gs[0]))

        with patch.object(p, "observe_backup", probe):
            depths = original(p, levels)
        row["stages"].append(snapshot(p, levels[0]))
        row.update(
            end_calls=p.boundary.env.calls,
            cached=p.metrics["projected_rows_reused"],
            projected=sum(len(bucket) for g in levels[1:] for bucket in g.rows),
        )
        return depths

    with (
        patch.object(fine, "build", begin),
        patch.object(regression, "coarse_to_fine", wrap),
        patch.object(hover184_trace, "regional_pack", capture),
    ):
        z = run(c, arm, trace=True)
    assert not z["stop"] and len(rows) == len(z["graphs"])
    return dict(
        arm=arm,
        source=z["source"],
        action=z["action"],
        calls=z["calls"],
        work=z["work"],
        origin=z["origin"],
        used=z["used"],
        digest=z["details"]["decision"],
        graphs=z["graphs"],
        probes=rows,
    )


def job(spec):
    folder, c, arm = spec
    path = folder / f"trace_{c}_{arm}.json.gz"
    if path.exists() and (
        arm not in ("full", "fixed") or "locked" in read(path)["graphs"][0][0]
    ):
        return
    z = trace(c, arm)
    first = read(folder / f"{c}_{arm}.json.gz")["records"][0]
    assert first["decision"] == z["digest"] and first["calls"] == z["calls"], (c, arm)
    _save(path, z)
    print(c, arm, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--arms", nargs="+", choices=TRACED, default=TRACED)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(
                job, ((args.folder, c, a) for c in args.cases for a in args.arms)
            )
        )

"""Reproduce strict hits, find first-arrival depth and follow a one-decision intervention."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import DISTANCES, ROOT, TEST, Limited, setup
from experiments.flight197_run import checkpoint, flags, measure
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp import regression
from namp.feedback import fork
from namp.graph import GOAL
from namp.training import _identity, _restore, _save


def goal_layers(g, z):
    # Reconstruct positive stopped mass, with first arrivals indexed from 1.
    assert g.regions.anchor(g.points[g.root]) is None
    hits = []
    for depth, layer in enumerate(z["paths"], 1):
        for i in layer:
            j = z["selected"][i]
            for target, prob, _, token in g.transitions(i, j):
                if target == GOAL and prob > 0:
                    assert token is not None and token[0] == "region"
                    hits.append(
                        [depth, z["arrivals"][i] * prob, g.rows[i][j].inferred, token[1]]
                    )
    assert abs(sum(x[1] for x in hits) - z["events"][GOAL]) < 1e-10
    return hits


def verify(z, root):
    seed = z["seed"]
    e = Limited(seed, z["distance"])
    p = setup(e)
    _restore(p, checkpoint(root, seed, "post"), _identity(p))
    p.branch += 1
    last = max(i for i, r in enumerate(z["records"]) if r["strict"])
    out = []
    for t, old in enumerate(z["records"][: last + 1]):
        if not old["strict"]:
            d, r = measure(p, "post")
        else:
            local, alt = fork(p), fork(p)
            base = regression.coarse_to_fine
            edges = []

            def trace(planner, levels):
                result = base(planner, levels)
                info = {g: chain for (g, _), chain in planner.chain_cache.items()}
                edges.append(
                    {
                        str(k): goal_layers(g, info[g])
                        for k, g in enumerate(levels)
                        if k and info[g]["events"].get(GOAL, 0) > 0
                    }
                )
                return result

            with patch.object(regression, "coarse_to_fine", trace):
                d, r = measure(p, "post")
            assert flags(r)["strict"]
            local.c = replace(local.c, max_scales=1)
            _, fine = measure(local, "fine")
            # Start from exactly the same planner history. Set positive coarse
            # regional values to zero at t only. Retain the resulting field.
            a = alt.boundary.env
            counter = []
            while not a.event(a.s) and a.steps < a.limit:
                other, s = measure(alt, "post", mask=a.steps == t)
                if a.steps == t:
                    assert np.array_equal(other.action, old["counter"]["null_action"])
                    assert np.allclose(s["q"], old["counter"]["null_q"], atol=1e-10, rtol=0)
                alt.execute(other)
                counter.append([s["action"], s["calls"], s["cpu"]])
            out.append(
                dict(
                    step=t,
                    edges=edges,
                    local_fine=fine,
                    continuation=counter,
                    event=a.event(a.s),
                    end=a.s,
                    repeat=[r["calls"], r["cpu"]],
                )
            )
        assert np.array_equal(r["action"], old["action"]) and np.allclose(
            r["q"], old["q"], atol=1e-10, rtol=0
        )
        p.execute(d)
        assert np.array_equal(e.s, old["state"])
    return out


def job(spec):
    folder, root, c, k = spec
    path = folder / f"{c}_{k}_post.json.gz"
    z = read(path)
    dst = folder / f"{c}_{k}_probe.json.gz"
    if any(r["strict"] for r in z["records"]) and not dst.exists():
        _save(dst, verify(z, root))
        print(c, k, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--existing", action="store_true")
    args = ap.parse_args()
    jobs = [
        (args.folder, args.root, c, k)
        for c in TEST
        for k in range(len(DISTANCES))
        if not args.existing or (args.folder / f"{c}_{k}_post.json.gz").is_file()
    ]
    preload()
    with get_context("fork").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, jobs))

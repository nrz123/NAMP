"""Symmetric fine-write sensitivity on all post-training decision states."""

import argparse
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight200 import ROOT, TEST
from experiments.flight200_pairs import intervention
from experiments.flight200_run import planner, pool_run
from experiments.hover180 import read
from namp.training import _save


def job(spec):
    folder, root, c, k = spec
    path = folder / f"{c}_{k}_fine.json.gz"
    if path.exists():
        return
    episode = read(folder / f"{c}_{k}_post.json.gz")
    p, digest = planner(root, c, k, "post")
    assert digest == episode["checkpoint"]
    rows = []
    for record in episode["log"]:
        alt, _ = intervention(p, "fine_off")
        d, r = measure(p, "post")
        assert list(d.action) == record["action"] and np.array_equal(record["q"], r["q"])
        assert r["contacts"] == record["contacts"]
        rows.append(dict(alt=alt, cost=[r["calls"], r["cpu"]]))
        p.execute(d)
        assert np.array_equal(p.boundary.env.s, record["state"])
    _save(path, rows)
    print(c, k, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [(args.folder, args.root, c, k) for c in TEST for k in (2, 1, 0)]
    pool_run(jobs, job, args.root, ["post"], args.workers)

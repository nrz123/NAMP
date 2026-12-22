"""One-decision interventions along the shared R200 baseline, with identical history."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight199_run import frozen
from experiments.flight200_pairs import shadow
from experiments.flight201 import LIMITS, ROOT, TEST, source, stopping
from experiments.flight201_run import observed, planner
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp.training import _save


def job(spec):
    folder, root, c = spec
    path = folder / f"same_{c}.json.gz"
    if path.exists():
        return
    results = []
    for k, data in enumerate(read(root / f"{c}.json.gz")):
        ref = data["fixed"]
        p, digest = planner(root, c, k, "fixed")
        assert ref["checkpoint"] == digest
        logs = []
        for t, old in enumerate(ref["log"]):
            clones = {m: shadow(p) for m in LIMITS if m != "fixed"}
            clones["fixed"] = p
            step = {}
            for arm in np.roll(list(LIMITS), (c + k + t) % len(LIMITS)).tolist():
                with stopping(arm):
                    d, r = observed(clones[arm])
                step[arm] = r
                if arm == "fixed":
                    selected = d
                    for key, v in r.items():
                        if key != "cpu":
                            np.testing.assert_equal(v, old[key])
            p.execute(selected)
            np.testing.assert_array_equal(p.boundary.env.s, old["state"])
            logs.append(step)
        results.append(logs)
    _save(path, results)
    print(c, sum(map(len, results)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    for g in ("a", "b"):
        frozen(source(g))
    with get_context("fork").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, args.root, c) for c in TEST]))

"""Controlled first expansion on a frozen R203 parent. No flight or training writes."""

import argparse
import gc
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight204_run import ROOT, TASKS, TEST, capture, frozen, planner, preload
from namp import search
from namp.training import _save

FIXED = ("base", "root", "root_mask", "root_plain", "root_mask_plain")


def controlled(root, c, t, arm):
    p, digest = planner(root, c, t, arm, parent=True)
    original = search.choose_direction

    def choose(p, g, z):
        nonlocal used
        credit = original(p, g, z)
        if used:
            return credit
        direction = search.candidates(p, g.exp)[0]
        assert not any(g.exp) and np.all(direction == 1)
        used = True
        return replace(credit, direction=direction, reference=None)

    used = False
    with patch.object(search, "choose_direction", choose):
        r, levels = capture(p)
    assert used and levels[0][1]["exp"][-1] == [1] * 12
    return dict(
        checkpoint=digest,
        arm=arm,
        seed=c,
        task=t,
        levels=levels[0][:2],
        cost=[r["calls"], r["cpu"]],
    )


def job(item):
    folder, root, c, t = item
    path = folder / f"{c}_{t}_fixed.json.gz"
    if path.exists():
        return
    gc.set_threshold(30000, 200, 200)
    rows = {a: controlled(root, c, t, a) for a in FIXED}
    for r in rows.values():
        assert r["levels"][0] == rows["base"]["levels"][0]
    _save(path, rows)
    print(c, t, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    preload()
    for g in ("a", "b"):
        frozen(a.root, g, True)
    gc.collect()
    gc.freeze()
    with get_context("fork").Pool(a.workers) as pool:
        list(pool.imap_unordered(job, [(a.folder, a.root, c, t) for c in TEST for t in TASKS]))

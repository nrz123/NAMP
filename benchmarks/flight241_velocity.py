"""Resolve observed velocity mismatch at first safe spatial entry, by component."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_cross import path
from benchmarks.flight240_summary import read
from benchmarks.flight241 import COLUMNS
from benchmarks.flight241_summary import arrival


def direction_error(v, lo, hi, axis):
    upper = np.maximum(lo * axis, hi * axis).sum()
    lower = np.minimum(lo * axis, hi * axis).sum()
    projection = v @ axis
    return float(projection - np.clip(projection, lower, upper))


def diagnose(folder, round_id):
    designs = dict(courses())
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if round_id == 240 and arm != "joint":
            continue
        if not any(r["digest"] for r in seq):
            continue
        states = path(designs[scene], seed, task, seq)
        for i, r in enumerate(seq):
            d = read(r)
            if "target" not in d:
                continue
            k, hit, error = arrival(states[i + 1 :], d["target"])
            if not k:
                continue
            x = states[i + k]
            axis = x[:2] - states[i, :2]
            axis = axis / np.linalg.norm(axis)
            lo, hi = np.asarray(d["target"])[:, 6:9]
            v = x[6:9]
            within = (v >= lo) & (v < hi)
            assert int(within.all()) == hit
            yield dict(
                experiment=round_id,
                scene=scene,
                seed=seed,
                task=task,
                arm=arm,
                step=i + 1,
                arrival=k,
                adopted=int(d["adopted"] >= 0),
                matched=hit,
                horizontal_miss=int(not within[:2].all()),
                vertical_miss=int(not within[2]),
                distance=error,
                along=direction_error(v[:2], lo[:2], hi[:2], axis),
                across=direction_error(v[:2], lo[:2], hi[:2], np.array([-axis[1], axis[0]])),
                speed=float(np.linalg.norm(v)),
                box_volume=float(np.prod(hi - lo)),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--prior", type=Path, default=Path("portability240"))
    args = ap.parse_args()
    write(
        args.folder / "velocity.csv", [*diagnose(args.prior, 240), *diagnose(args.folder, 241)]
    )

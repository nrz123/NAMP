"""Positions and controls at the first divergence on each R247/R248 outcome flip."""

import argparse
import csv
from math import hypot
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight248 import COLUMNS, SCOPES, designs
from scenarios.flight248 import PassageFlight


def compare(pair, data, *, scopes=SCOPES, environments=designs):
    name, s, t = pair["scene"], int(pair["seed"]), pair["task"]
    cls = dict(environments())[name]
    step = int(pair["action_step"])
    out = dict(
        scope=next(k for k, ids in scopes if s in ids),
        scene=name,
        seed=s,
        task=t,
        step=step,
        before=pair["before"],
        after=pair["after"],
        gain=pair["gain"],
    )
    origin = None
    for arm in (pair["reference"], pair["comparison"]):
        env = cls(s, t)
        g = PassageFlight(env)
        seq = data[name, s, t, arm]
        prefix = []
        for i, r in enumerate(seq, 1):
            if i == step:
                if origin is None:
                    origin = env.s.copy()
                    out.update(
                        x=origin[0],
                        y=origin[1],
                        speed=hypot(*origin[6:8]),
                        distance=hypot(*g.error(origin)),
                        gap_m=g.wall_gap(origin),
                    )
                else:
                    np.testing.assert_array_equal(env.s, origin)
                    z = read(r).get("roll", {})
                    j = z.get("chosen", -1)
                    out.update(
                        held=z.get("held", ""),
                        source=z["sources"][j] if j >= 0 else "",
                        bias=z.get("bias", ""),
                        nominal_gap=z["rows"][j][2] if j >= 0 else "",
                        nominal_length=z["rows"][j][1] if j >= 0 else "",
                        stress_draws=2 if z.get("draws") else 0,
                    )
                out[arm + "_full"] = r["full"]
                out[arm + "_control"] = r["action"]
            env.step(action(r))
            if i >= step:
                gap, index = min(
                    (hypot(env.s[0] - x, env.s[1] - y) - g.post_radius, j)
                    for j, (x, y) in enumerate(g.posts)
                )
                prefix.append((gap, i, index))
        gap, when, idx = min(prefix)
        out[arm + "_end"] = len(seq)
        out[arm + "_min_gap_m"] = gap
        out[arm + "_closest_step"] = when
        out[arm + "_post"] = idx
        out[arm + "_end_distance"] = seq[-1]["distance"]
    return out


def collect(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    with (folder / "pairs.csv").open(newline="") as fp:
        rows = [
            compare(r, data)
            for r in csv.DictReader(fp)
            if r["reference"] == "R247" and int(r["gain"]) and not int(r["cut"])
        ]
    if rows:
        write(folder / "flips.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    collect(ap.parse_args().folder)

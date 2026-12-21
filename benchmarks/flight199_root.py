"""Audit where expansion stops when only the live root cell is protected."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight198_motion import cell
from experiments.flight199 import DISTANCES, ROOT, TEST, read
from namp.coordinates import FineFrame
from scenarios.flight197 import Flight


def inspect(root):
    for c in TEST:
        trials = read(root / f"{c}.json.gz")
        for k, case in enumerate(trials):
            ref = case["center"]["initial"][0][-1]
            if ref["root_code"] != -1:
                continue
            e = Flight(c, DISTANCES[k])
            x = case["root_neg"]
            p = x["initial"][0][-1]
            assert p["root_code"] == 0 or p["root_code"] == 1
            frame = FineFrame(*x["frame"])
            outcome = "absorbed"
            actual = match = wind_match = source_center = ""
            if p["modal"]:
                target, code, _, a, _ = p["modal"][0]
                outcome = {-1: "fail", 0: "live", 1: "goal", 2: "dead"}.get(code, "unknown")
                if target is not None:
                    next_s = np.asarray(e.transition(e.s, a))
                    actual = e.event(next_s)
                    match = cell(frame, p["exp"], next_s) == tuple(target)
                    next_s[6:9] += e.wind[0]
                    wind_match = cell(frame, p["exp"], next_s) == tuple(target)
                    assert actual == e.event(next_s)
                    center = frame.physical(np.array(target) * (1 << np.array(p["exp"][-1])))
                    source_center = e.event(center)
            yield dict(
                seed=c,
                distance=e.distance,
                same_chart=p["exp"] == ref["exp"],
                first=outcome,
                center=source_center,
                event=actual,
                nominal_grid=match,
                wind_grid=wind_match,
            )


def failures(root):
    """Count all violated bounds at the first actual terminal step."""
    for c in TEST:
        trials = read(root / f"{c}.json.gz")
        for k, case in enumerate(trials):
            for arm, x in sorted(case.items()):
                if x["event"] != -1:
                    continue
                u, v, z, r, t, y = x["log"][-1]["state"][:6]
                fields = dict(
                    horizontal=u * u + v * v >= Flight.boundary_radius**2,
                    altitude=abs(z) >= 1,
                    tilt=r * r + t * t >= 0.75**2,
                    yaw=abs(y) >= 1,
                )
                assert any(fields.values())
                yield dict(
                    seed=c, distance=DISTANCES[k], arm=arm, step=len(x["log"]), z=z, **fields
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    rows = list(inspect(args.root))
    table(args.root / "failures.csv", list(failures(args.root)), args.write)
    table(args.root / "root_exit.csv", rows, args.write)
    for d in DISTANCES:
        print(
            d,
            Counter(
                (r["first"], r["center"], r["event"], r["nominal_grid"])
                for r in rows
                if r["distance"] == d
            ),
        )

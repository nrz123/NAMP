"""Record real regional access order while checking against frozen R186 trajectories."""

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments import hover181 as trial
from experiments.hover180 import CAP, read, snapshot
from experiments.hover180_run import Meter
from experiments.hover181_warm import preload
from experiments.hover184 import describe, settings
from experiments.hover186 import CASES
from experiments.hover186 import ROOT as BASE
from namp.regions import RegionField, RegionView
from namp.training import _save, training_session

ROOT = BASE.parent / "portability187"


def record(c):
    ref = read(BASE / f"{c}.json.gz")["data"]["all_long"]["batch"]
    env = Meter(c)
    cfg, cls = settings("on_all")
    with (
        patch.object(trial, "Planner", partial(cls, engine="batch")),
        patch.object(trial, "CFG", cfg),
    ):
        p, meta = trial.setup(env, "auto")
    field = p.regions
    np.testing.assert_array_equal(meta["used"], ref["used"])
    np.testing.assert_array_equal(meta["origin"], ref["origin"])
    latest, update = RegionField._latest, RegionView.update_region
    # Positive entries are writes. Negative entries are reads of the corresponding
    # point. Intern coordinates once so that temporary logs stay small.
    points = {}
    widths = {}
    steps = []

    latest_prior = None

    def observe(f, center):
        nonlocal latest_prior
        r = latest(f, center)
        x = points.setdefault(center, len(points))
        ops.append(-x - 1)
        if r is not None:
            stats["hits"] += 1
            if r.revision <= before:
                stats["inherited"] += 1
        latest_prior = r
        return r

    def write(view, point, incoming, p, variance=0.0):
        revision = field.revision
        result = update(view, point, incoming, p, variance)
        if field.revision != revision:
            center = view.center(point)
            w = widths.setdefault(view.width, len(widths))
            item = field._boxes[view.width][center]
            assert ops[-1] == -points[center] - 1
            old = latest_prior
            stats["fused"] += int(old is not None and old.revision <= before)
            logs.append((points[center], w, item.value, item.variance))
            ops.append(len(logs))
        return result

    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "s.gz", source=snapshot(trial.stream(c))) as (info, _),
    ):
        assert info["loaded"] and info["before"]["state_sha256"] == ref["source"]
        p.branch += 1
        for expected in ref["records"]:
            before = field.revision
            assert p.regions is field and field.inherited_through == before
            stats = dict(hits=0, inherited=0, fused=0)
            ops, logs = [], []
            start = env.calls - env.steps if env.steps else 0
            env.ceiling = start + CAP
            with (
                patch.object(RegionField, "_latest", observe),
                patch.object(RegionView, "update_region", write),
            ):
                a, d, _, stop, *_ = trial.decide(env, p, None, None, None)
            assert env.calls - env.steps - start == expected["calls"] <= CAP
            assert stop == expected["stop"]
            if stop:
                assert stop == "calls"
                break
            assert describe(p, d)["decision"] == expected["decision"]
            assert list(a) == expected["action"]
            assert before + len(logs) == field.revision
            p.execute(d)
            assert p.regions is field and field.revision == before + len(logs)
            assert field.inherited_through == field.revision
            np.testing.assert_array_equal(env.s, expected["state"])
            steps.append(dict(ops=ops, writes=logs, **stats))
    return dict(
        case=c, points=list(points), widths=list(widths), steps=steps, source=ref["source"]
    )


def job(spec):
    folder, c = spec
    path = folder / f"{c}.json.gz"
    if path.exists():
        return
    z = record(c)
    _save(path, z)
    print(c, len(z["steps"]), sum(len(s["writes"]) for s in z["steps"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cases", nargs="+", type=int, default=CASES)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, [(args.folder, c) for c in args.cases]))

"""Off-clock first-decision memory samples and exhaustive active binding checks."""

import argparse
from multiprocessing import get_context
from unittest.mock import patch

from benchmarks.flight_trials import verify_csv
from benchmarks.hover187 import retained
from experiments.hover180 import read
from experiments.hover181_warm import preload
from experiments.hover184 import run
from experiments.hover188 import CASES, ENGINES, ROOT
from namp.mapped import MappedField
from namp.regional import RegionPlanner
from namp.regions import Estimate, RegionField


def sample(c):
    result = dict(case=c)
    release = MappedField.release_queries
    plan = RegionPlanner.plan

    def before_release(f):
        if not getattr(f, "slots", None):
            return release(f)
        assert "live_bytes" not in result
        result["live_bytes"] = retained(f)
        ordinary = fixed = 0
        for view in f._views.values():
            for pt, record in view.links.items():
                center = view.center(pt)
                anchor = f._anchor(f.frame.physical(center))
                if anchor is None:
                    assert record is RegionField._latest(f, center)
                    ordinary += 1
                else:
                    assert record == Estimate(anchor, 0.0, 0)
                    fixed += 1
        assert ordinary == len(f.slots) == f.bound
        result.update(ordinary=ordinary, fixed=fixed)
        release(f)
        assert not f.slots and not any(f.columns)
        assert all(not v.links and not v.fixed for v in f._views.values())

    def measured(p, **kwargs):
        decision = plan(p, **kwargs)
        result[p.engine + "_bytes"] = retained(p.regions)
        return decision

    archived = read(ROOT / f"{c}.json.gz")["data"]["audit"]
    with (
        patch.object(MappedField, "release_queries", before_release),
        patch.object(RegionPlanner, "plan", measured),
    ):
        for k in ENGINES:
            z = run(c, "on_all", "audit", engine=k)
            assert z["stop"] is None
            assert z["details"] == archived[k]["details"]
    result["cache_bytes"] = result["live_bytes"] - result["mapped_bytes"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--save", action="store_true", help="Write platform-specific byte samples"
    )
    args = parser.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = list(pool.imap(sample, CASES))
    if args.save:
        verify_csv(ROOT, "memory", rows, True)
    print(
        "first-decision means",
        {key: sum(r[key] for r in rows) / len(rows) for key in rows[0] if key != "case"},
    )

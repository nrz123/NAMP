"""Post-hoc decision divergence and cache audit on the exact visited states."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight248_support import decode
from benchmarks.flight249_summary import RANGES
from benchmarks.flight259 import COLUMNS, designs
from namp.horizon import search
from namp.route_risk import SelectiveBudget
from scenarios.flight252 import HorizonFlight


class WithoutReuse(SelectiveBudget):
    reuse = False


def divergence(old, new):
    for a, b in zip(old, new):
        if a["policy"] == b["policy"] and action(a) == action(b):
            continue
        x, y = (read(r).get("forecast", {}) for r in (a, b))
        if y.get("keep") and not x.get("keep"):
            why = "retain"
        elif "rescue" in y:
            why = "correct"
        elif y.get("skip_pressure"):
            why = "skip"
        else:
            why = "other"
        return why, int(b["step"])
    return "same", 0


def inspect(job):
    key, old, new = job
    why, step = divergence(old, new)
    first = next((int(b["step"]) for a, b in zip(old, new) if action(a) != action(b)), 0)
    env = dict(designs())[key[0]](*key[1:])
    env.ceiling = 100000
    g = HorizonFlight(env)
    prior = expected = None
    count = charged = raw = 0
    for r in new:
        assert not r["cut"]
        g.observe(env.s, expected)
        expected = env.predict_many([env.s.copy()], [action(r)])[0]
        f = read(r).get("forecast")
        if f:
            origin = env.feat(env.s).copy()
            before = env.calls
            _, u = search(
                env,
                g,
                prior,
                f["bias"],
                allocation=WithoutReuse(True, 8000),
                contains=lambda x: not np.any(np.abs(x - origin) > RANGES),
            )
            assert env.calls - before == u["calls"] >= f["calls"]
            for field in (
                "keep",
                "selected",
                "hits",
                "policy",
                "gap",
                "steps",
                "checks",
                "changed",
                "skip_pressure",
            ):
                assert u.get(field) == f.get(field), (key, r["step"], field)
            count += 1
            charged += f["calls"]
            raw += u["calls"]
        env.step(action(r))
        prior = decode(json.loads(r["policy"])) if r["policy"] else None
    a, b = [int(seq[-1]["event"] == "1") for seq in (old, new)]
    return dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        cause=why,
        policy_or_action=step,
        action=first,
        route=a,
        r259=b,
        gain=b - a,
        forecasts=count,
        charged=charged,
        uncached=raw,
        saved=raw - charged,
    )


def audit(folder, out, workers):
    old, new = [trials(folder.glob(a + "_*.csv"), COLUMNS) for a in ("Route", "R259")]
    jobs = [(k[:3], old[(*k[:3], "Route")], v) for k, v in sorted(new.items())]
    assert len(old) == len(jobs) == 960
    with get_context("fork").Pool(workers) as pool:
        data = pool.map(inspect, jobs, chunksize=8)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "divergence.csv", data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    audit(args.folder, args.out, args.workers)

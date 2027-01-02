"""Exploratory probability checks conditional on a nominal prefix, outside planning."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight234_summary import write
from benchmarks.flight246 import Measured
from benchmarks.flight250_effects import read
from benchmarks.flight258 import SCOPES, designs
from experiments.flight258 import make
from namp.deadline import guarded_recovery
from namp.fixed_grid import Window
from namp.guarded_review import GuardedReview
from namp.rolling_recovery import programs

DRAWS = 32


class LoggedReview(GuardedReview):
    def continuation(self, p, point, exp):
        result = super().continuation(p, point, exp)
        p.probe_scale = tuple(map(int, exp))
        return result


def selection(source):
    groups = defaultdict(list)
    strata = {s: n for n, ids in SCOPES for s in ids}
    for path in sorted((source / "traces").glob("R258_*.csv")):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                if r["step"] != "1" or not r["audit"]:
                    continue
                z = json.loads(r["audit"])
                tests = z.get("corridor", {}).get("checks", [])
                if tests:
                    groups[strata[int(r["seed"])]].append(
                        (r["scene"], int(r["seed"]), r["task"], r)
                    )
    rng = np.random.default_rng(25832)
    for name, _ in SCOPES:
        items = sorted(groups[name])
        for i in sorted(rng.choice(len(items), min(16, len(items)), replace=False)):
            yield items[i]


def scales(base, folder, shard, sample):
    data = []
    for scene, seed, task, record in sample:
        if (seed - 101) % 8 != shard:
            continue
        env = dict(designs())[scene](seed, task)
        p = make(seed, env, "R258", Measured)
        p.updates_factory = LoggedReview
        p.span2 = 0.0
        row = next(evaluate(p, base, "R258", REPORT))
        assert not row["cut"] and row["calls"] == int(record["calls"])
        assert list(p.executed) == [float(x) for x in record["action"].split()]
        assert (
            json.loads(json.dumps(p.audit["corridor"]))
            == json.loads(record["audit"])["corridor"]
        )
        data.append(dict(scene=scene, seed=seed, task=task, exp=json.dumps(p.probe_scale)))
    if data:
        write(folder / f"scale{shard}.csv", data)


def physical(scene, seed, task, record, exp, index, continuations=None):
    env = dict(designs())[scene](seed, task)
    p = make(seed, env, "R258", Measured)
    g = p.guidance
    g.observe(env.s, None)
    assert not p.center_on_state
    window = getattr(p, "window_type", Window)(p)
    assert np.all(np.asarray(exp) <= window.limits)
    sim = p.boundary
    env.ceiling = 100000

    def cell(x):
        return window.project(sim.point(sim.register(x)), exp)

    z = json.loads(record["audit"])
    fs = list(dict.fromkeys(guarded_recovery(env.limit, (-1, 1))))
    if z["discovery"]["extra"]:
        fs += list(dict.fromkeys(programs(env.limit, g.section(env.s, env.limit)[3], 0.0)))
    for k, a, b, _, checks in z["corridor"]["checks"]:
        x = env.s.copy()
        for t in range(b):
            if t == a:
                start = x.copy()
            x = env.predict_many([x], [fs[k].action(g, x, t)])[0]
        dest = cell(x)
        assert not env.event(x) and cell(start) != dest

        def classify(winds):
            y = start.copy()
            for j, w in enumerate(winds):
                u = fs[k].action(g, y, a + j)
                y = env.predict_many([y], [u])[0]
                y[6:9] += w
                if env.event(y) or not window.contains(env.feat(y)):
                    return 0
            return int(cell(y) == dest)

        signed = [classify(w) for w in g.paired_wind(start, b - a, False)]
        assert signed == [v[2] for v in checks]
        q = 0.5 + 0.25 * sum(signed)
        outcomes = []
        # This is conditional on the nominal incoming velocity and zero previous
        # disturbance, not on the wind realization used by the original flight.
        wind_source = dict(designs())[scene](seed, task)
        wind_source.steps = a
        wind_source.wind[:a] = 0
        tally = defaultdict(int)
        for draw in range(DRAWS):
            wind_source.resample_future(26000000 + DRAWS * index + draw)
            outcomes.append(classify(wind_source.wind[a:b]))
            if continuations is not None:
                # Keep the original feedback policy through the remaining horizon.
                # Grid/window misses do not terminate a real flight.
                y = start.copy()
                event = 0
                kind = "outside"
                inside = True
                assert len(dest) == 12 and fs[k].remaining == env.limit
                for t in range(a, env.limit):
                    u = fs[k].action(g, y, t)
                    y = env.predict_many([y], [u])[0]
                    y[6:9] += wind_source.wind[t]
                    event = env.event(y)
                    if event:
                        if t < b:
                            kind = "early"
                        break
                    if t < b:
                        inside = inside and window.contains(env.feat(y))
                        if inside and t + 1 == b:
                            assert np.array_equal(env.feat(y)[:3], y[:3])
                            final = cell(y)
                            if final == dest:
                                kind = "joint"
                            elif final[:3] == dest[:3]:
                                kind = "position_only"
                            else:
                                kind = "different_position"
                assert int(kind == "joint") == outcomes[-1]
                result = (
                    "success"
                    if event == 1
                    else "limit"
                    if event == 0
                    else "post"
                    if env.clearance(y) <= 0
                    else "boundary"
                )
                tally[kind, result] += 1
        if continuations is not None:
            assert sum(tally.values()) == DRAWS
            y = x.copy()
            for t in range(b, env.limit):
                y = env.predict_many([y], [fs[k].action(g, y, t)])[0]
                if env.event(y):
                    break
            for kind in sorted({kind for kind, _ in tally}):
                continuations.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        task=task,
                        policy=k,
                        start=a,
                        end=b,
                        predicted=q,
                        nominal_success=int(env.event(y) == 1),
                        endpoint=kind,
                        **{
                            outcome: tally[kind, outcome]
                            for outcome in ("success", "limit", "post", "boundary")
                        },
                    )
                )
        y = np.array(outcomes)
        yield dict(
            scene=scene,
            seed=seed,
            task=task,
            policy=k,
            start=a,
            end=b,
            predicted=q,
            observed=y.mean(),
            matches=sum(outcomes),
            draws=DRAWS,
            brier_old=float(np.mean((1 - y) ** 2)),
            brier_new=float(np.mean((q - y) ** 2)),
        )


def score(rows):
    for name in ("all", 0.5, 0.75, 1.0):
        items = [r for r in rows if name == "all" or r["predicted"] == name]
        if not items:
            continue
        groups = defaultdict(list)
        for r in items:
            groups[r["seed"]].append(r["brier_new"] - r["brier_old"])
        weights = np.random.default_rng(258).multinomial(
            len(groups), [1 / len(groups)] * len(groups), 20000
        )
        changes = (weights @ np.array([sum(v) for v in groups.values()])) / (
            weights @ np.array([len(v) for v in groups.values()])
        )
        lo, hi = np.quantile(changes, [0.025, 0.975])
        stats = {
            k: float(np.mean([r[k] for r in items]))
            for k in ("predicted", "observed", "brier_old", "brier_new", "brier_constant")
        }
        yield dict(
            group=name,
            seeds=len(groups),
            segments=len(items),
            **stats,
            change=stats["brier_new"] - stats["brier_old"],
            lo=lo,
            hi=hi,
        )


def audit(source, inputs, out, suffix=None):
    continuations = [] if suffix is not None else None
    chart = {
        (r["scene"], int(r["seed"]), r["task"]): tuple(json.loads(r["exp"]))
        for r in read(inputs, "scales")
    }
    sample = list(selection(source))
    assert len(sample) == len(chart)
    rows = [
        r
        for j, (n, s, t, record) in enumerate(sample)
        for r in physical(n, s, t, record, chart[n, s, t], j, continuations)
    ]
    if continuations is not None:
        write(suffix, continuations)
    # A leave-one-seed-out reference detects a gain caused only by shrinking
    # a deterministic edge toward the mean. It is never available to the policy.
    for r in rows:
        other = [x["observed"] for x in rows if x["seed"] != r["seed"]]
        q = float(np.mean(other))
        r["constant"] = q
        r["brier_constant"] = r["observed"] * (1 - q) ** 2 + (1 - r["observed"]) * q**2
    out.mkdir(exist_ok=True, parents=True)
    write(out / "calibration.csv", rows)
    write(out / "calibration_summary.csv", list(score(rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--continuation", type=Path, help="Record fixed feedback outcomes by endpoint"
    )
    args = ap.parse_args()
    audit(args.source, args.inputs, args.out, args.continuation)

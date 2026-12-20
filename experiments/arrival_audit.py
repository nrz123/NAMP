"""R167 独立进程内对照。保持原始 NAMP 文件不变。"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.failure_trace import launch
from experiments.horizon_audit import ARCHIVE as PRIOR
from experiments.horizon_audit import (
    CFG,
    SETTINGS,
    STEP,
    Exhausted,
    Meter,
    Recorder,
    checkpoint,
    observe,
    read,
)
from experiments.horizon_audit import NEW as OLD
from namp import fine, frontier, sampling
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage

ARCHIVE = PRIOR.parent / "portability167"
NEW = range(167101, 167133)
CAP = 4000
ARMS = "ABCD"


def previous(g, c):
    return next(
        x
        for x in read(PRIOR / f"batch_{8 + (c - 166101) // 4:02}.json.gz")
        if x["main"]["case"] == c and x["main"]["stream"] == g
    )


def resample(dist, n, uniform=None):
    assert n in (2, 4)

    def pick(q):
        for h, m in dist:
            q -= m
            if q <= 0:
                return h
        return dist[-1][0]

    if uniform is None:
        return tuple(
            tuple(map(pick, qs[:n]))
            for qs in ((0.125, 0.625, 0.375, 0.875), (0.875, 0.375, 0.625, 0.125))
        )
    return tuple(
        tuple(uniform[j][i] if i % 2 else pick(qs[i // 2]) for i in range(n))
        for j, qs in enumerate(((0.25, 0.75), (0.75, 0.25)))
    )


@contextmanager
def treatment(arm):
    assert arm in ARMS
    stats = Counter()
    if arm == "A":
        yield stats
        return
    arrivals = {}
    build0, admit0, extra0, bank0, key0 = (
        fine.build,
        fine._admit,
        frontier._new_witnesses,
        sampling.bank,
        sampling.row_key,
    )

    def build(p, root):
        arrivals.clear()
        return build0(p, root)

    def remember(p, buckets, points):
        for pt in points:
            weights = buckets[pt]
            mass = sum(weights.values())
            assert mass > 0 and pt not in arrivals
            assert all(p.boundary.point(h) == pt for h in weights)
            dist = tuple((h, w / mass) for h, w in sorted(weights.items()) if w > 0)
            arrivals[pt] = dist
            stats["admitted"] += 1
            stats["multiple"] += int(len(dist) > 1)

    def admit(p, active, graph, edges):
        added = admit0(p, active, graph, edges)
        buckets = defaultdict(Counter)
        for _, (kind, pt), w, _, sources in edges:
            if kind == "unknown" and pt in added:
                for h, share in sources.items():
                    buckets[pt][h] += w * share
        remember(p, buckets, added)
        return added

    def extra(p, known, resolved):
        handles = extra0(p, known, resolved)
        points = {p.boundary.point(h) for h in handles}
        buckets = defaultdict(Counter)
        for h, w in resolved.items():
            pt = p.boundary.point(h)
            if pt in points and not p.boundary.event(h):
                buckets[pt][h] += w
        remember(p, buckets, points)
        return handles

    def sig(p, k):
        if k == p.plan_root:
            return None
        return "uniform" if arm == "B" else arrivals[p.boundary.point(k)]

    def key(p, k, a):
        old = key0(p, k, a)
        return old if k == p.plan_root else (*old, sig(p, k))

    def cached(p, k, action, fitted=False):
        token = (p.boundary.point(k), action, fitted, sig(p, k))
        if token not in p.row_cache:
            p.row_cache[token] = fine._make_row(p, k, action, fitted)
        return p.row_cache[token]

    def bank(p, k, count=None):
        n = count or p.c.samples
        if k == p.plan_root:
            return ((k,) * n,) * 2
        if arm == "B":
            return bank0(p, k, count)
        return resample(sig(p, k), n, bank0(p, k, n) if arm == "D" else None)

    with ExitStack() as stack:
        for obj, name, fn in [
            (fine, "build", build),
            (fine, "_admit", admit),
            (frontier, "_new_witnesses", extra),
            (fine, "_cached_row", cached),
            (sampling, "row_key", key),
            (sampling, "bank", bank),
        ]:
            stack.enter_context(patch.object(obj, name, fn))
        yield stats


class Capture(Recorder):
    def commit(self, p, g, backed):
        if self.active is not None and g.source_exp is None:
            self.forced = [launch(g, self.active[1], j) for j in range(5)]
        super().commit(p, g, backed)


def run(g, c, arm):
    assert asdict(CFG) == read(SETTINGS / "config.json.gz")
    cold = c in OLD
    prev = previous(g, c) if cold else None
    if cold and len(prev["main"]["steps"]) < STEP:
        return dict(case=c, stream=g, arm=arm, skipped=True)
    env = Meter(c)
    env.limit_calls = CAP
    p = Planner(env, CFG)
    p.memory = Capture()
    assert env.calls == 45 and not p.c.use_b
    steps = []
    capture = None
    stopped = False
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
        treatment(arm) as stats,
    ):
        assert info["loaded"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(n, n.visits.clone(), n.returns.clone()) for n in p.tree.values()]
        p.branch += 1
        source = info["before"]["state_sha256"]
        if cold:
            for step in prev["main"]["steps"][: STEP - 1]:
                assert env.step(step["action"]).tolist() == step["state"]
        while env.steps < env.limit and not env.event(env.s):
            start = env.calls - env.steps if steps else 0
            env.limit_calls = start + CAP
            try:
                if env.steps + 1 == STEP:
                    d, capture = observe(p)
                    capture["forced"] = p.memory.forced
                else:
                    d = p.plan()
            except Exhausted:
                stopped = True
                break
            cost = env.calls - env.steps - start
            assert all(r["search"] and r["priors"] == 3 for r in d.passes)
            if cold:
                if arm == "A":
                    assert _digest([cost, len(d.passes), d.action]) == _digest(
                        prev["controls"]["base"]["ends"][0]
                    )
                break
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=[r["path"] for r in d.passes],
                    cost=cost,
                )
            )
        assert not p.C.updates and not p.explore and old == _digest(p.C.checkpoint_weights())
        assert all(
            np.array_equal(n.visits, v) and np.array_equal(n.returns, w) for n, v, w in tree
        )
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
        assert env.calls - env.steps == 45 + p.metrics["oracle_samples"]
    return dict(
        case=c,
        stream=g,
        arm=arm,
        source=source,
        h=p.h,
        origin=p.boundary.frame.origin,
        steps=steps,
        record=capture,
        calls=env.calls - env.steps,
        stopped=stopped,
        stats=dict(stats),
    )


def job(spec):
    folder, g, c, arm = spec
    path = folder / f"{g}_{c}_{arm}.json.gz"
    if path.exists():
        return
    try:
        data = run(g, c, arm)
        _save(path, data)
        print(g, c, arm, data.get("calls"), len(data.get("steps", [])), flush=True)
    except Exception:
        print("ERROR", spec, flush=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(
            pool.imap_unordered(
                job,
                [
                    (args.folder, g, c, arm)
                    for pair in zip(NEW, OLD, strict=True)
                    for c in pair
                    for g in "ab"
                    for arm in ARMS
                ],
            )
        )

"""保存动作和前向图，在离线副本上审计时域，不向规划器提供未来信息。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

from experiments.horizon_audit import law
from experiments.hover180 import ARCHIVE, CAP, CFG, FINE, TEST, Hover, snapshot
from namp.diffusion import ForwardChain
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage


class Exhausted(Exception):
    pass


class Meter(Hover):
    ceiling = CAP

    def predict(self, s, a):
        if self.calls - self.steps >= self.ceiling:
            raise Exhausted
        return super().predict(s, a)

    def predict_many(self, states, actions, **kwargs):
        remaining = max(0, self.ceiling - (self.calls - self.steps))
        if len(states) > remaining:
            # Charge the exact affordable prefix, just like sequential prediction.
            if remaining:
                super().predict_many(states[:remaining], actions[:remaining])
            raise Exhausted
        return super().predict_many(states, actions, **kwargs)

    def step(self, a):
        self.ceiling += 1
        return super().step(a)


def pack(g, z):
    chosen = [rows[j] for rows, j in zip(g.rows, z["selected"], strict=True)]
    src = [
        r.action if g.source_exp is None else None if r.inferred else int(r.action[1])
        for r in chosen
    ]
    rows = [
        [int(i), t, law(g, i, chosen[i])]
        for t, layer in enumerate(z["paths"], 1)
        for i in layer
    ]
    return dict(exp=g.exp, points=g.points, root=g.root, src=src, rows=rows)


def observe(p):
    work = [0, 0, 0, 0]
    frozen = []
    original = ForwardChain.advance
    prepare = p.memory.prepare

    def expand(self, g, selected, admit=None):
        k = 0 if g.source_exp is None else 2
        work[k] += len(self.mass)
        work[k + 1] += sum(len(g.rows[i][selected[i]].prob) for i in self.mass)
        return original(self, g, selected, admit)

    def record(pp, g, z, counts):
        frozen.append((g, z))
        return prepare(pp, g, z, counts)

    before = p.metrics.copy()
    cpu = process_time()
    start = perf_counter()
    d = None
    with (
        patch.object(ForwardChain, "advance", expand),
        patch.object(p.memory, "prepare", record),
    ):
        try:
            d = p.plan()
        except Exhausted:
            pass
    wall = perf_counter() - start
    cpu = process_time() - cpu
    result = dict(cpu=cpu, wall=wall, work=work)
    if d is None:
        return None, result
    n = p.c.max_scales
    assert 3 <= len(d.passes) <= 4
    assert all(w["search"] and w["priors"] == len(w["path"]) < n for w in d.passes)
    assert not d.verification["calls"]
    result["graphs"] = []
    pos = 0
    for w in d.passes:
        end = pos + 1 + len(w["path"])
        levels = [pack(g, z) for g, z in frozen[pos:end][::-1]]
        assert [g["exp"].tolist() for g in levels[1:]] == w["path"]
        result["graphs"].append(levels)
        pos = end
    assert pos == len(frozen)
    result["paths"] = [w["path"] for w in d.passes]
    result["counters"] = {
        k: p.metrics[k] - before[k]
        for k in (
            "chain_expanded_nodes",
            "fine_build_unique_expanded",
            "soft_transfers",
            "interpolated_points_built",
            "continuous_proposals",
            "prior_calls",
            "restored_puct_context_hits",
            "complete_iterations",
            "oracle_samples",
        )
    }
    assert work[0] + work[2] >= result["counters"]["chain_expanded_nodes"]
    return d, result


def run(c, arm, source=None, cap=CAP):
    if source is None:
        source = ARCHIVE / "a" / "initial.json.gz" if arm == "fine" else snapshot(arm)
    cfg = FINE if arm == "fine" else CFG
    e = Meter(c)
    p = Planner(e, cfg)
    steps = []
    abort = None
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and not p.explore
        p.branch += 1
        old = _digest(p.C.checkpoint_weights())
        visits = info["before"]["visits"]
        while e.steps < e.limit and not e.event(e.s):
            start = e.calls - e.steps if e.steps else 0
            e.ceiling = start + cap
            d, r = observe(p)
            r["calls"] = e.calls - e.steps - start
            assert 0 < r["calls"] <= cap
            if d is None:
                abort = r
                break
            assert r["calls"] == r["counters"]["oracle_samples"] + (
                0 if e.steps else cfg.warmup + len(e.actions)
            )
            p.execute(d)
            steps.append(dict(action=d.action, state=e.s.tolist(), reward=stage(e), **r))
        assert not p.C.updates and _digest(p.C.checkpoint_weights()) == old
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == visits
    f = p.boundary.frame
    return dict(
        case=c,
        arm=arm,
        source=info["before"]["state_sha256"],
        h=f.h,
        origin=f.origin,
        steps=steps,
        abort=abort,
    )


def job(spec):
    folder, c, arm = spec
    path = folder / f"{c}_{arm}.json.gz"
    if path.exists():
        return
    data = run(c, arm)
    _save(path, data)
    print(c, arm, len(data["steps"]), bool(data["abort"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--arms", nargs="+", choices=["fine", "a", "b"], default=["fine", "a", "b"]
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cases", nargs="+", type=int, default=TEST)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(
                job, [(args.folder, c, a) for c in args.cases for a in args.arms]
            )
        )

"""R163 只读观察库存规划，记录每轮价值回传和配对方向分支。"""

import argparse
from copy import copy
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.diverse import read
from experiments.endurance import ARCHIVE as PRIOR
from experiments.endurance import CFG, source
from namp import policy, uncertainty
from namp.feedback import fork
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage
from scenarios.shocks import Buffer

ARCHIVE = PRIOR.parent / "portability163"
CASES = range(163101, 163133)
PROBES = CASES[:8]
TIMES = (6, 8)
GROUPS = [(g, c) for c in CASES for g in "ab"]


def checkpoint(g):
    return source(PRIOR, "buffer", g, "r32")


def estimates(p, graph):
    return uncertainty.estimates(graph, graph.root, p.c, p.layer_decay).tolist()


class Observer:
    """只读原有回传事件。完整轮次的终点在内存提交后读取。"""

    def __init__(self, p):
        self.p = p
        self.rounds = []
        self.pending = None

    def finish(self):
        graph = self.pending
        if graph is None:
            return
        p = self.p
        row = self.rounds[-1]
        q = uncertainty.estimates(graph, graph.root, p.c, p.layer_decay)
        missing = policy.root_missing(graph)
        score, log = uncertainty.adjust(p, graph, q - p.layer_decay * np.array(missing))
        row.update(q=q.tolist(), missing=missing, std=log["std"], score=score.tolist())
        self.pending = None

    def __call__(self, levels, graph, phase):
        p = self.p
        fine = graph is levels[0]
        if graph is levels[-1] and phase == "begin":
            self.finish()
            self.rounds.append(dict(scales=[]))
        row = self.rounds[-1]
        if phase == "begin":
            self.start = p.metrics["soft_transfers"]
            self.old = graph.values()
            row["scales"].append(
                dict(
                    exp=graph.exp.tolist(),
                    nodes=graph.n,
                    before=graph.read(graph.root),
                    inherited=graph.read(graph.root),
                    writes=0,
                    changed=0,
                )
            )
            if fine:
                # 本层独立表已由原规划器计算。除数值表之外只读同图同候选。
                assert not any(r.inferred for group in graph.rows for r in group)
                local = copy(graph)
                local.store = p.memory.local[graph.cache_key]
                local.variance = p.memory.local_variance[graph.cache_key]
                rows = graph.rows[graph.root]
                row.update(
                    actions=[r.action for r in rows],
                    cost=[r.cost for r in rows],
                    begin=estimates(p, graph),
                    direct=estimates(p, graph),
                    local=estimates(p, local),
                )
        elif phase == "inherit":
            row["scales"][-1].update(
                inherited=graph.read(graph.root),
                writes=p.metrics["soft_transfers"] - self.start,
                changed=int(np.count_nonzero(abs(graph.values() - self.old) > 1e-10)),
            )
            if fine:
                row["direct"] = estimates(p, graph)
        elif phase == "0":
            row["scales"][-1]["end"] = graph.read(graph.root)
            if fine:
                row["backup"] = estimates(p, graph)
                self.pending = graph


def observed_plan(p):
    trace = Observer(p)
    p.observe_backup = trace
    try:
        d = p.plan()
        trace.finish()
    finally:
        del p.observe_backup
    for row, report in zip(trace.rounds, d.passes, strict=True):
        assert report["search"] and report["path"] == [s["exp"] for s in row["scales"][-2::-1]]
        assert report["priors"] == len(report["path"]) and report["missing"] == row["missing"]
        assert row["scales"][-1]["end"] == report["after"]
        row["depths"] = report["depths"]
    last = trace.rounds[-1]
    assert list(zip(last["actions"], last["score"])) == d.candidates
    assert d.verification["calls"] == 0 and "horizon" not in d.verification["risk"]
    assert len(d.credits) == sum(len(r["path"]) for r in d.passes)
    return d, trace.rounds


def branch(shadow, d, it):
    index = sum(len(row["path"]) for row in d.passes[: it - 1])
    if not d.passes[it - 1]["path"] or d.credits[index].reference is None:
        return None
    other = d.credits[index].alternative().direction.tolist()
    chosen = d.credits[index].direction.tolist()
    assert chosen != other
    env = shadow.boundary.env
    calls = env.calls
    steps = []
    while not env.event(env.s) and env.steps < env.limit:
        decision = shadow.plan(alternative_level=index if not steps else None)
        if not steps:
            assert decision.credits[index].direction.tolist() == other
            assert [r["path"] for r in decision.passes[: it - 1]] == [
                r["path"] for r in d.passes[: it - 1]
            ]
        shadow.execute(decision)
        steps.append(
            dict(
                action=decision.action,
                state=env.s.tolist(),
                reward=stage(env),
                paths=[r["path"] for r in decision.passes],
            )
        )
    return dict(chosen=chosen, other=other, calls=env.calls - calls - len(steps), steps=steps)


def trace(g, c):
    assert asdict(CFG) == read(PRIOR / "config.json.gz")
    env = Buffer(c)
    p = Planner(env, CFG)
    steps = []
    traces = []
    alternatives = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "read.gz", source=checkpoint(g)) as (info, _),
    ):
        assert info["loaded"]
        saved = info["before"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(node, node.visits.clone(), node.returns.clone()) for node in p.tree.values()]
        p.branch += 1
        while env.steps < env.limit and not env.event(env.s):
            step = env.steps + 1
            shadows = [fork(p), fork(p)] if c in PROBES and step in TIMES else []
            d, rounds = observed_plan(p)
            traces.append(rounds)
            for i, shadow in enumerate(shadows, 1):
                alternatives.append(dict(step=step, iteration=i, run=branch(shadow, d, i)))
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=[r["path"] for r in d.passes],
                )
            )
        assert not p.explore and not p.C.updates and _digest(p.C.checkpoint_weights()) == old
        assert all(
            np.array_equal(n.visits, v) and np.array_equal(n.returns, w) for n, v, w in tree
        )
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == saved["visits"]
    main = dict(
        task="buffer",
        stream=g,
        case=c,
        phase="r32",
        source=saved["state_sha256"],
        steps=steps,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
    )
    return dict(main=main, trace=traces, alternatives=alternatives)


def target(folder, g, c):
    return folder / f"{g}_{c}.json.gz"


def job(spec):
    folder, g, c = spec
    path = target(folder, g, c)
    if not path.exists():
        r = trace(g, c)
        _save(path, r)
        print(g, c, len(r["main"]["steps"]), len(r["alternatives"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for g, c in GROUPS]))

"""R165 在主决策完成后隔离五个根行为，保留原轨迹。"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.return_trace import ARCHIVE as PRIOR
from experiments.return_trace import CASES, CFG, checkpoint, read, target
from namp import fine, policy, uncertainty
from namp.feedback import fork
from namp.graph import FAIL, UNKNOWN, event_of
from namp.inheritance import MultiscaleMemory
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage
from scenarios.shocks import Buffer

ARCHIVE = PRIOR.parent / "portability165"
NEW = range(165101, 165133)
GROUPS = [(g, c) for c in (*CASES, *NEW) for g in "ab"]
STEP = 8


def command(action):
    return round(2 * action[0])


def follow(graph, chain, back, j):
    """原图上固定首行。按层合并相同格点，只向首次到达的下一层传递质量。"""
    layers = [{graph.root: 1.0}]
    seen = {graph.root}
    fail = unknown = stopped = 0.0
    first = 0
    arcs = []
    for depth in range(CFG.depth):
        src = layers[-1]
        if not src:
            break
        nxt = Counter()
        edges = {}
        for i, m in src.items():
            a = j if depth == 0 else chain["selected"][i]
            dest = Counter()
            for (lab, _), p in graph.rows[i][a].prob.items():
                kind, k = to = graph.resolve(i, lab)
                if to == FAIL:
                    fail += p * m
                    dest[None] += p
                elif kind == "unknown" or to == UNKNOWN:
                    first = first or depth + 1
                    unknown += p * m
                elif kind == "known" and k not in seen:
                    nxt[k] += m * p
                    dest[k] += p
                else:
                    stopped += p * m
            edges[i] = dest
        arcs.append(edges)
        layers.append(nxt)
        seen.update(nxt)
    assert abs(fail + unknown + stopped + sum(layers[-1].values()) - 1) < 1e-9
    result = dict(fail=fail, unknown=unknown, first=first, depth=len(arcs))
    if j != chain["selected"][graph.root]:
        return result
    assert abs(fail - chain["events"].get(FAIL, 0)) < 1e-9
    # 从末层计算沿原前向行触碰失败的条件概率。
    suffix = {}
    for edges in reversed(arcs):
        for i, targets in edges.items():
            suffix[i] = sum(p * (1 if k is None else suffix[k]) for k, p in targets.items())
    assert abs(suffix[graph.root] - fail) < 1e-9
    live = {graph.root: 1.0}
    switches = []
    kept = 0.0
    for depth, edges in enumerate(arcs):
        nxt = Counter()
        for i, m in live.items():
            old = command(graph.rows[i][chain["selected"][i]].action)
            new = command(graph.rows[i][back[i]].action)
            if depth and old != new:
                if suffix[i] > 0:
                    switches.append(
                        dict(
                            layer=depth + 1,
                            point=graph.points[i],
                            before=old,
                            after=new,
                            mass=m * suffix[i],
                        )
                    )
                continue
            for k, prob in edges[i].items():
                if k is None:
                    kept += m * prob
                else:
                    nxt[k] += m * prob
        live = nxt
    assert abs(kept + sum(x["mass"] for x in switches) - fail) < 1e-9
    return dict(**result, switches=switches, kept=kept)


def ages(g, row, clock, time, step):
    hist = Counter()
    for alpha, law in [(1 - CFG.cross_weight, row.prob), (CFG.cross_weight, row.validation)]:
        for (lab, _), prob in law.items():
            if event_of(lab) is not None:
                continue
            kind, k = g.resolve(g.root, lab)
            if kind == "known":
                k = g.points[k]
            assert (k in clock) == (k in g.store)
            t, s = clock.get(k, (time + 1, step + 1))
            hist[time - t, step - s] += alpha * prob
    return [[t, s, m] for (t, s), m in sorted(hist.items())]


class Monitor(MultiscaleMemory):
    def __init__(self):
        super().__init__()
        self.clock = {}
        self.time = 0
        self.rows = []
        self.active = None

    def prepare(self, p, g, chain, counts):
        backed = super().prepare(p, g, chain, counts)
        if g.source_exp is None and p.boundary.env.steps + 1 == STEP:
            self.active = g, chain, {}
        return backed

    def commit(self, p, g, backed):
        super().commit(p, g, backed)
        if g.source_exp is not None:
            return
        self.time += 1
        step = p.boundary.env.steps + 1
        for k in backed:
            self.clock[k] = (self.time, step)
        if self.active is None:
            return
        graph, chain, back = self.active
        self.active = None
        assert graph is g and set(g.points[i] for i in back) == backed
        rows = g.rows[g.root]
        q = uncertainty.estimates(g, g.root, CFG, p.layer_decay)
        score, _ = uncertainty.adjust(
            p, g, q - p.layer_decay * np.array(policy.root_missing(g))
        )
        info = []
        for j, r in enumerate(rows):
            info.append(
                dict(
                    action=r.action,
                    q=q[j],
                    score=score[j],
                    ages=ages(g, r, self.clock, self.time, step),
                    **follow(g, chain, back, j),
                )
            )
        self.rows.append(dict(t=self.time, front=int(chain["selected"][g.root]), rows=info))


def observe(p):
    original = uncertainty.backup

    def record(g, i, cfg, decay, local=False):
        a = original(g, i, cfg, decay, local)
        cur = p.memory.active
        if cur is not None and g is cur[0] and not local:
            cur[2][i] = a
        return a

    with patch.object(uncertainty, "backup", record):
        d = p.plan()
    assert len(d.credits) == 3 * len(d.passes)
    logs = p.memory.rows
    assert len(logs) == len(d.passes)
    for r, log in zip(d.passes, logs, strict=True):
        log["path"] = r["path"]
        assert r["search"] and r["priors"] == 3
        assert [x["action"] for x in log["rows"][:5]] == p.actions
    assert [(x["action"], x["score"]) for x in logs[-1]["rows"]] == d.candidates
    p.memory.rows = []
    return d, logs


def clone(p):
    # 决策票中的搜索对象不应作为下一次规划的状态复制。
    ticket = p._decision_ticket
    p._decision_ticket = None
    try:
        return fork(p)
    finally:
        p._decision_ticket = ticket


def probe(p, j):
    s = clone(p)
    env = s.boundary.env
    calls = env.calls
    logs = []
    build = fine.build

    def focus(planner, root):
        assert planner is s
        if j is not None:
            planner.root_target = planner.actions[j]
        return build(planner, root)

    # 仅副本使用已有的补点接口。每组迭代达到三轮时结束，不再追加补缺轮。
    with (
        patch.object(fine, "build", focus),
        patch.object(policy, "next_root_action", lambda *args: None),
    ):
        for _ in range(5 if j is None else 1):
            d, rows = observe(s)
            assert len(rows) == 3 and env.steps == STEP - 1
            if j is not None:
                assert all(r["front"] == j for r in rows)
            logs.extend(rows)
    return dict(calls=env.calls - calls, logs=logs)


def choose(branches, ix):
    return int(
        np.argmax([branch["logs"][ix]["rows"][j]["score"] for j, branch in enumerate(branches)])
    )


def rollout(p, d, j):
    s = clone(p)
    env = s.boundary.env
    calls = env.calls
    ticket = replace(d, action=s.actions[j])
    s._decision_ticket = ticket
    steps = []
    while not env.event(env.s) and env.steps < env.limit:
        s.execute(ticket)
        steps.append(dict(action=ticket.action, state=env.s.tolist(), reward=stage(env)))
        if env.event(env.s) or env.steps >= env.limit:
            break
        ticket = s.plan()
    return dict(calls=env.calls - calls - len(steps), steps=steps)


def trace(g, c):
    env = Buffer(c)
    p = Planner(env, CFG)
    assert type(p.memory) is MultiscaleMemory and asdict(CFG) == read(PRIOR / "config.json.gz")
    p.memory = Monitor()
    steps = []
    test = None
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
    ):
        assert info["loaded"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(n, n.visits.clone(), n.returns.clone()) for n in p.tree.values()]
        p.branch += 1
        while env.steps < env.limit and not env.event(env.s):
            if env.steps + 1 == STEP:
                d, base = observe(p)
                independent = [probe(p, j) for j in range(5)]
                free = probe(p, None)
                choices = [choose(independent, -1), choose([free] * 5, -1)]
                runs = {str(j): rollout(p, d, j) for j in sorted(set(choices))}
                test = dict(
                    base=base, independent=independent, free=free, choices=choices, runs=runs
                )
            else:
                d = p.plan()
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=[r["path"] for r in d.passes],
                )
            )
        assert not p.C.updates and not p.explore and old == _digest(p.C.checkpoint_weights())
        assert all(
            np.array_equal(n.visits, v) and np.array_equal(n.returns, w) for n, v, w in tree
        )
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    main = dict(
        task="buffer",
        case=c,
        stream=g,
        phase="r32",
        steps=steps,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
        source=info["before"]["state_sha256"],
    )
    if c in CASES:
        assert _digest(main) == _digest(read(target(PRIOR, g, c))["main"])
    return dict(main=main, test=test)


def job(spec):
    folder, g, c = spec
    path = target(folder, g, c)
    if not path.exists():
        r = trace(g, c)
        _save(path, r)
        print(g, c, len(r["main"]["steps"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for g, c in GROUPS]))

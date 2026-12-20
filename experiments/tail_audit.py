"""R170 在完整决策外做格点截断统计和单分支续推，独立存档。"""

import argparse
from collections import Counter
from copy import copy
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.arrival_audit import CAP, treatment
from experiments.horizon_audit import CFG, SETTINGS, Exhausted, Meter, checkpoint, command, read
from experiments.reverse_history import trace_row
from namp import policy, uncertainty
from namp.graph import event_of
from namp.inheritance import MultiscaleMemory
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage

ARCHIVE = SETTINGS.parent / "portability170"
NEW = range(170101, 170133)
ARMS = "ABCD"
WINDOW = range(7, 11)


def merge(old, new, w):
    paths = Counter()
    for a, d in ((w, old), (1 - w, new)):
        if a:
            for k, v in d.items():
                paths[k] += a * v
    return dict(paths)


def rules(q, score, depth, u, h):
    short = max(0.0, 1 - depth / h)
    return dict(
        A=score,
        B=score - (max(q, 0.0) * short if u > 0 else 0.0),
        C=score - max(q, 0.0) * u,
        priority=max(score, 0.0) * short * u,
    )


class TailMemory(MultiscaleMemory):
    def __init__(self):
        super().__init__()
        self.tab = {}
        self.paths = {}

    def prepare(self, p, g, chain, counts):
        self.sim = p.boundary
        if g.source_exp is None:
            self.graph = g
        return super().prepare(p, g, chain, counts)

    def follow(self, g, i, j):
        r = g.rows[i][j]
        s = self.sim._states[g.groups[i][0]]
        vec = trace_row(r, g, i, self.tab, CFG_GAMMA, s[2], self.sim.env.limit)
        paths = {}
        if vec[3] > 0:
            edge = next(iter(r.prob))
            assert event_of(edge[0]) is None
            kind, k = g.resolve(i, edge[0])
            if kind == "known":
                k = g.points[k]
            assert len(r.front[edge]) == 1
            y = tuple(self.sim._states[next(iter(r.front[edge]))])
            cmd = command(r.action)
            if k not in self.tab:
                paths = {((cmd,), y): 1.0}
            else:
                paths = {
                    ((cmd,) + codes, leaf): w for (codes, leaf), w in self.paths[k].items()
                }
        assert abs(sum(paths.values()) - vec[3]) < 1e-9
        return vec, paths

    def track(self):
        old = uncertainty.backup

        def backup(g, i, cfg, decay, local=False):
            if not local or g.source_exp is not None:
                return old(g, i, cfg, decay, local)
            assert decay == CFG_GAMMA
            k = g.points[i]
            w = cfg.value_fusion_p if g.assigned(i) else 0.0
            assert g.assigned(i) == (k in self.tab)
            j = old(g, i, cfg, decay, local)
            vec, paths = self.follow(g, i, j)
            self.tab[k] = w * self.tab.get(k, np.zeros(7)) + (1 - w) * vec
            self.paths[k] = merge(self.paths.get(k, {}), paths, w)
            assert abs(sum(self.tab[k][:3]) - g.read(i)) < 1e-9
            assert abs(sum(self.paths[k].values()) - self.tab[k][3]) < 1e-9
            return j

        return patch.object(uncertainty, "backup", backup)


CFG_GAMMA = Meter.gamma


def features(p, d):
    mem = p.memory
    g = mem.graph
    env = p.boundary.env
    h = min(p.c.depth, env.limit - env.steps)
    rows = []
    q = uncertainty.estimates(g, g.root, p.c, p.layer_decay)
    for j, (act, score) in enumerate(d.candidates):
        assert act == g.rows[g.root][j].action
        v, paths = mem.follow(g, g.root, j)
        depth = float(v[6])
        u = float(v[3])
        assert abs(sum(v[3:6]) - 1) < 1e-9
        best = None
        if paths:
            seq, leaf = max(paths, key=paths.get)
            best = dict(seq=seq, leaf=leaf, mass=paths[seq, leaf])
        rows.append(
            dict(
                action=act,
                cmd=command(act),
                q=float(q[j]),
                depth=depth,
                u=u,
                fail=float(v[4]),
                closed=float(v[5]),
                tail=best,
                **rules(float(q[j]), score, depth, u, h),
            )
        )
    return rows


def eligible(rows):
    by = {}
    for j, r in enumerate(rows):
        if r["priority"] <= 0:
            continue
        if r["cmd"] not in by or r["priority"] > rows[by[r["cmd"]]]["priority"]:
            by[r["cmd"]] = j
    return list(by.values())


def extend(p, rows, j, room):
    if j is None:
        return dict(index=None, status="none", delta=0.0, cost=0)
    env = p.boundary.env
    r = rows[j]
    b = Meter(env.seed)
    b.limit_calls = room
    s = env.s.copy()
    path = r["tail"]
    result = dict(index=j, status="mismatch", delta=0.0)
    try:
        for cmd in path["seq"]:
            s = b.predict(s, [cmd / 2])
            if b.event(s):
                break
        result["arrived"] = s.tolist()
        if tuple(s) == tuple(path["leaf"]) and not b.event(s) and s[2] < env.limit:
            # 从同一初态校准同一格长。续推只继承两份学习参数，不拷贝轨迹中的局部价值。
            probe = Planner(b, CFG)
            assert np.array_equal(probe.h, p.h)
            probe.C = p.C
            probe.tree = {k: copy(v) for k, v in p.tree.items()}
            probe.legacy = p.legacy.copy()
            probe.branch = p.branch
            b.s = s
            b.steps = int(s[2])
            b.calls += b.steps
            choice = probe.plan()
            assert all(item["search"] and item["priors"] == 3 for item in choice.passes)
            value = next(
                score for action, score in choice.candidates if action == choice.action
            )
            result.update(
                status="extended",
                leaf_score=value,
                leaf_action=choice.action,
                paths=[v["path"] for v in choice.passes],
                delta=path["mass"] * env.gamma ** len(path["seq"]) * value,
            )
    except Exhausted:
        result.update(status="limit", delta=0.0)
    result["cost"] = b.calls - b.steps
    assert 0 < result["cost"] <= room
    return result


def scores(rows, arm, extra=None):
    if arm in "ABC":
        return [r[arm] for r in rows]
    selected = extra["index"]
    return [
        r["A"]
        + (
            extra["delta"]
            if selected is not None
            and r["cmd"] == rows[selected]["cmd"]
            and r["tail"] == rows[selected]["tail"]
            else 0.0
        )
        for r in rows
    ]


def decide(p, d, arm, cost):
    rows = features(p, d)
    g = p.memory.graph
    env = p.boundary.env
    obs = arm == "A" and env.steps + 1 in WINDOW
    probes = {}
    if arm == "D" or obs:
        valid = eligible(rows)
        j = max(valid, key=lambda i: rows[i]["priority"], default=None)
        probes["D"] = extend(p, rows, j, CAP - cost)
        if obs:
            rng = np.random.default_rng([170, env.seed, env.steps])
            random = int(rng.choice(valid)) if valid else None
            probes["R"] = probes["D"] if j == random else extend(p, rows, random, CAP - cost)
    choices = {}
    for key in "ABCDR" if obs else "A" if arm == "A" else "A" + arm:
        values = np.array(scores(rows, key, probes.get(key)))
        i = policy.execution_choice(p, g, g.root, values, int(values.argmax()))
        choices[key] = i
    assert rows[choices["A"]]["action"] == d.action and d.verification["calls"] == 0
    chosen = choices[arm]
    if chosen != choices["A"]:
        d = replace(d, action=rows[chosen]["action"])
        p._decision_ticket = d
    return d, dict(rows=rows, choices=choices, probes=probes)


def run(g, c, a):
    assert asdict(CFG) == read(SETTINGS / "config.json.gz")
    env = Meter(c)
    env.limit_calls = CAP
    p = Planner(env, CFG)
    p.memory = TailMemory()
    steps = []
    logs = []
    total = 0
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
        treatment("C"),
    ):
        assert info["loaded"] and not p.c.use_b and env.calls == 45
        old = _digest(p.C.checkpoint_weights())
        tree = [(n, n.visits.clone(), n.returns.clone()) for n in p.tree.values()]
        p.branch += 1
        source = info["before"]["state_sha256"]
        while env.steps < env.limit and not env.event(env.s):
            start = env.calls - env.steps if env.steps else 0
            env.limit_calls = start + CAP
            with p.memory.track():
                d = p.plan()
            assert all(x["search"] and x["priors"] == 3 for x in d.passes)
            main = env.calls - env.steps - start
            d, log = decide(p, d, a, main)
            cost = main + (log["probes"]["D"]["cost"] if a == "D" else 0)
            assert cost <= CAP and env.calls - env.steps - start == main
            total += cost
            logs.append(dict(base=main, **log))
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=[x["path"] for x in d.passes],
                    cost=cost,
                )
            )
        assert not p.C.updates and not p.explore and old == _digest(p.C.checkpoint_weights())
        assert all(
            np.array_equal(n.visits, v) and np.array_equal(n.returns, w) for n, v, w in tree
        )
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
        assert env.calls - env.steps == 45 + p.metrics["oracle_samples"]
    return dict(case=c, arm=a, stream=g, steps=steps, source=source, calls=total, logs=logs)


def job(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    try:
        data = run(g, c, a)
        _save(path, data)
        print(g, c, a, len(data["steps"]), flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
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
                job, [(args.folder, g, c, a) for c in NEW for g in "ab" for a in "ADBC"]
            )
        )

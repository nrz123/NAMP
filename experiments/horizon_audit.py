"""R166 只读冻结图，按物理动力学调用上限比较完整决策。"""

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.return_trace import ARCHIVE as SETTINGS
from experiments.root_audit import ARCHIVE as PRIOR
from experiments.root_audit import (
    CFG,
    STEP,
    Buffer,
    checkpoint,
    command,
    read,
    target,
)
from experiments.root_audit import NEW as OLD
from namp import uncertainty
from namp.coordinates import FineFrame
from namp.graph import FAIL, event_of
from namp.inheritance import MultiscaleMemory
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage

ARCHIVE = PRIOR.parent / "portability166"
NEW = range(166101, 166133)
CAP = 2000
HIGH = 4000
BATCHES = 4
ARMS = ("base", "depth", "points", "precision")
GROUPS = [(g, c) for c in (*OLD, *NEW) for g in "ab"]


def config(arm):
    if arm == "depth":
        return replace(CFG, depth=24)
    if arm == "points":
        return replace(CFG, budget=16, budget_cap=20)
    assert arm in ("main", "base", "precision")
    return CFG


class Exhausted(Exception):
    pass


class Meter(Buffer):
    limit_calls = CAP

    def training_identity(self):
        # 仅增加调用计数上限，保持原库存场景标识。
        return Buffer(self.seed).training_identity()

    def predict(self, state, action):
        if self.calls - self.steps >= self.limit_calls:
            raise Exhausted
        return super().predict(state, action)


def law(g, i, r):
    edges = []
    for (lab, h), mass in r.prob.items():
        assert h == 1 and mass > 0
        if lab[0] == "delta":
            dst = tuple(x + y for x, y in zip(g.points[i], lab[1], strict=True))
        else:
            dst = None
        kind, k = g.resolve(i, lab)
        edges.append([dst, k if kind == "event" else 0, mass])
    return edges


def pack_graph(g, c, back):
    rows = []
    for dep, layer in enumerate(c["paths"], 1):
        for i in layer:
            r = g.rows[i][c["selected"][i]]
            if g.source_exp is None:
                source = command(r.action)
                reverse = command(g.rows[i][back[i]].action)
            else:
                source = None if r.inferred else int(r.action[1])
                reverse = None
            rows.append([int(i), dep, source, reverse, law(g, i, r)])
    # 即使在下层未展开，抽象行也可能直接选中该源点。
    origin = []
    for i, j in enumerate(c["selected"]):
        r = g.rows[i][j]
        origin.append(
            command(r.action)
            if g.source_exp is None
            else None
            if r.inferred
            else int(r.action[1])
        )
    return dict(
        exp=g.exp,
        points=g.points,
        origin=origin,
        root=g.root,
        rows=rows,
        fail=c["events"].get(FAIL, 0),
    )


def root_samples(p, g):
    out = []
    for j, r in enumerate(g.rows[g.root][:5]):
        assert r.action == p.actions[j]
        key = ((g.points[g.root], p.c.samples, p.c.gaussian_sigma), r.action)
        groups = p.raw[key]
        samples = []
        for part, dist in zip(groups, (r.prob, r.validation), strict=True):
            actual = [p.boundary._states[k] for k in part]
            samples.append(actual)
            assert (
                abs(
                    sum(p.boundary.env.event(s) != 0 for s in actual) / len(part)
                    - sum(m for (lab, _), m in dist.items() if event_of(lab) == FAIL)
                )
                < 1e-10
            )
        out.append(samples)
    return out


class Recorder(MultiscaleMemory):
    def __init__(self):
        super().__init__()
        self.logs = []
        self.active = None
        self.frames = []

    def prepare(self, p, g, chain, counts):
        backed = super().prepare(p, g, chain, counts)
        if p.boundary.env.steps + 1 == STEP:
            self.active = (g, chain, {})
        return backed

    def commit(self, p, g, backed):
        super().commit(p, g, backed)
        if self.active is None:
            return
        graph, c, back = self.active
        self.active = None
        assert graph is g and set(g.points[i] for i in back) == backed
        self.frames.append(pack_graph(g, c, back))
        if g.source_exp is None:
            assert len(self.frames) == 4
            self.logs.append(self.frames[::-1])
            self.frames = []
            self.samples = root_samples(p, g)


def observe(p):
    original = uncertainty.backup

    def wrapped(g, i, cfg, decay, local=False):
        a = original(g, i, cfg, decay, local)
        cur = p.memory.active
        if cur is not None and g is cur[0] and not local:
            cur[2][i] = a
        return a

    with patch.object(uncertainty, "backup", wrapped):
        d = p.plan()
    logs = p.memory.logs
    p.memory.logs = []
    for graphs, report in zip(logs, d.passes, strict=True):
        assert [x["exp"].tolist() for x in graphs[1:]] == report["path"]
        assert report["search"] and report["priors"] == 3
    assert len(d.credits) == len(logs) * 3
    return d, dict(graphs=logs, samples=p.memory.samples, action=d.action, scores=d.candidates)


def primary(p, env, c, g, source):
    steps = []
    capture = None
    while env.steps < env.limit and not env.event(env.s):
        if env.steps + 1 == STEP:
            d, capture = observe(p)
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
    main = dict(
        task="buffer",
        case=c,
        stream=g,
        phase="r32",
        steps=steps,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
        source=source,
    )
    if c in OLD:
        assert _digest(main) == _digest(read(target(PRIOR, g, c))["main"])
    return dict(main=main, record=capture)


def bounded(p, env, steps):
    for step in steps[: STEP - 1]:
        assert env.step(step["action"]).tolist() == step["state"]
    assert env.steps == STEP - 1 and env.calls - env.steps == 45
    ends = []
    record = None
    hit = False
    for _ in range(BATCHES):
        try:
            d, r = observe(p)
        except Exhausted:
            hit = True
            break
        record = r
        ends.append([env.calls - env.steps, len(d.passes), d.action])
    paid = env.calls - env.steps
    assert paid == 45 + p.metrics["oracle_samples"] <= env.limit_calls
    assert not hit or paid == env.limit_calls
    return dict(paid=paid, ends=ends, hit=hit, record=record)


def run(g, c, arm, steps=None, cap=CAP):
    env = (Buffer if arm == "main" else Meter)(c)
    env.limit_calls = cap
    p = Planner(env, config(arm))
    assert type(p.memory) is MultiscaleMemory and not p.c.use_b
    p.memory = Recorder()
    h = p.boundary.frame
    if arm == "precision":
        assert not p.boundary._states
        p.boundary.frame = FineFrame(np.array(h.h) * [0.5, 0.5, 1.0], h.origin)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
    ):
        assert info["loaded"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(n, n.visits.clone(), n.returns.clone()) for n in p.tree.values()]
        p.branch += 1
        source = info["before"]["state_sha256"]
        result = primary(p, env, c, g, source) if arm == "main" else bounded(p, env, steps)
        assert not p.C.updates and not p.explore and old == _digest(p.C.checkpoint_weights())
        assert all(
            np.array_equal(n.visits, v) and np.array_equal(n.returns, w) for n, v, w in tree
        )
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    return dict(**result, h=p.h, origin=h.origin, source=source)


def job(spec):
    folder, g, c = spec
    path = target(folder, g, c)
    if path.exists():
        return
    assert asdict(CFG) == read(SETTINGS / "config.json.gz")
    data = run(g, c, "main")
    steps = data["main"]["steps"]
    if c in NEW and len(steps) >= STEP:
        data["controls"] = {arm: run(g, c, arm, steps) for arm in ARMS}
    _save(path, data)
    print(
        g,
        c,
        len(steps),
        [len(z["ends"]) for z in data.get("controls", {}).values()],
        flush=True,
    )


def extend(spec):
    folder, g, c = spec
    path = target(folder, g, c)
    if not path.exists():
        return
    data = read(path)
    if "controls" not in data or "high" in data:
        return
    steps = data["main"]["steps"]
    high = {}
    for arm, q in data["controls"].items():
        if not q["hit"]:
            continue
        hi = run(g, c, arm, steps, HIGH)
        assert _digest(hi["ends"][: len(q["ends"])]) == _digest(q["ends"])
        high[arm] = hi
    data["high"] = high
    _save(path, data)
    print(g, c, "high", len(high), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(
            pool.imap_unordered(
                extend if args.extend else job, [(args.folder, g, c) for g, c in GROUPS]
            )
        )

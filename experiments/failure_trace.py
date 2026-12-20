"""R164 记录真实链，并在隔离的数值表上重放冻结图。"""

import argparse
from collections import Counter
from copy import copy
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from experiments.return_trace import ARCHIVE as PREVIOUS
from experiments.return_trace import (
    CFG,
    GROUPS,
    Observer,
    checkpoint,
    read,
    target,
)
from namp import regression, uncertainty
from namp.abstraction import Projection
from namp.diffusion import ForwardChain
from namp.graph import DEAD, FAIL, GOAL, PRUNED, REPEAT, UNKNOWN, event_of
from namp.inheritance import MultiscaleMemory
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage
from scenarios.shocks import Buffer

ARCHIVE = PREVIOUS.parent / "portability164"
TOL = 1e-10


def clone(g):
    other = copy(g)
    other.store = g.store.copy()
    other.variance = g.variance.copy()
    return other


class Recorder(MultiscaleMemory):
    """原 prepare 完成后，保留第一次继承之前的值及本轮冻结链。"""

    def prepare(self, p, g, chain, counts):
        backed = super().prepare(p, g, chain, counts)
        self.frames[g] = dict(base=clone(g), chain=chain, counts=counts, backed=backed)
        return backed


def fail(law):
    return sum(v for (label, _), v in law.items() if event_of(label) == FAIL)


def mass(g, c):
    events = c["events"]
    hits = []
    for depth, indices in enumerate(c["paths"]):
        hits.append(
            sum(c["layers"][depth][i] * fail(g.rows[i][c["selected"][i]].prob) for i in indices)
        )
    assert abs(sum(hits) - events.get(FAIL, 0)) < TOL
    unknown = sum(v for k, v in events.items() if k[0] == "unknown") + events.get(UNKNOWN, 0)
    tail = sum(c["layers"][-1].values()) if len(c["layers"]) > len(c["paths"]) else 0
    assert (
        abs(
            unknown
            + tail
            + sum(events.get(k, 0) for k in (FAIL, DEAD, PRUNED, REPEAT, GOAL))
            - 1
        )
        < 1e-8
    )
    return dict(
        exp=g.exp.tolist(),
        fail=sum(hits),
        hits=hits,
        unknown=unknown,
        tail=tail,
        dead=events.get(DEAD, 0),
        repeat=events.get(REPEAT, 0),
        pruned=events.get(PRUNED, 0),
        any_row=any(fail(r.prob) > 0 for group in g.rows for r in group),
        selected=int(c["selected"][g.root]),
        depth=len(hits),
    )


def projection(child, lower, parent, upper):
    """逐行查保留量，再按下层前向到达质量计算上层访问与选行。"""
    expanded = {i for layer in lower["paths"] for i in layer}
    reached = {j for layer in upper["paths"] for j in layer}
    rows = interpolated = positive = 0
    base = other = delta = delta2 = absent = switched = kept = 0.0
    for j, group in enumerate(parent.rows):
        for k, r in enumerate(group):
            if r.action[0] == "interpolated":
                interpolated += 1
                assert not fail(r.prob)
                continue
            assert r.action[0] == "abstract"
            i = r.action[1]
            a = lower["selected"][i]
            assert parent.lower_selected_rows[i] == a
            old = child.rows[i][a]
            f = fail(old.prob)
            rows += 1
            base += f
            other += fail(r.prob)
            positive += int(f > 0)
            delta += abs(f - fail(r.prob))
            delta2 += abs(fail(old.validation) - fail(r.validation))
            w = f * lower["arrivals"].get(i, 0) if i in expanded else 0.0
            if j not in reached:
                absent += w
            elif upper["selected"][j] != k:
                switched += w
            else:
                kept += w
    assert rows == child.n
    # 到达但未展开的深度上限层不能计作失败。
    return dict(
        rows=rows,
        positive=positive,
        inferred=interpolated,
        pre=base,
        post=other,
        error=delta,
        validation_error=delta2,
        absent=absent,
        switched=switched,
        kept=kept,
    )


def launch(graph, chain, j):
    chosen = chain["selected"].copy()
    chosen[graph.root] = j
    f = ForwardChain(graph.root)
    for _ in range(CFG.depth):
        if not f.mass:
            break
        f.advance(graph, chosen)
    missing = sum(v for k, v in f.events.items() if k[0] == "unknown" or k == UNKNOWN)
    hit = f.events.get(FAIL, 0.0)
    assert (
        abs(
            missing
            + hit
            + sum(f.mass.values())
            + sum(f.events.get(k, 0) for k in (DEAD, PRUNED, REPEAT))
            - 1
        )
        < 1e-8
    )
    return dict(hit=hit, unknown=missing, depth=len(f.layers))


def retained(frame, j, gamma):
    """提交后从未在本轮回传的细层后继读取的概率及其折扣贡献。"""
    g = frame["base"]
    r = g.rows[g.root][j]
    mass = value = 0.0
    for a, law in [(1 - CFG.cross_weight, r.prob), (CFG.cross_weight, r.validation)]:
        for (lab, h), p in law.items():
            if event_of(lab) is not None:
                continue
            kind, k = g.resolve(g.root, lab)
            if kind == "known":
                k = g.points[k]
            if k not in frame["backed"] and k in frame["commit"]:
                mass += a * p
                value += a * p * gamma**h * frame["commit"][k]
    return [mass, value]


# 通道 0 为实际价值，1:5 为各来源尺度的本轮失败贡献（正数表示扣除）。
# 5 仅去掉失败项的时间折扣，6 只去除当前显式旧值份额后的总值。
def old_vector(value):
    return np.array([value, 0.0, 0.0, 0.0, 0.0, 0.0, value])


def row_vector(g, i, j, level, values, decay):
    row = g.rows[i][j]
    out = old_vector(-row.cost)
    cross = CFG.cross_weight if level == 0 and not g.dead(i) else 0.0
    for alpha, law, rewards in [
        (1 - cross, row.prob, row.rewards),
        (cross, row.validation, row.validation_rewards),
    ]:
        if not alpha:
            continue
        for edge, prob in law.items():
            label, h = edge
            event = event_of(label)
            w = alpha * prob
            z = w * decay**h
            if event is not None:
                if event == FAIL:
                    out[1 + level] += z
                    out[5] += w
                    out[[0, 6]] -= z
                elif event == GOAL:
                    out[[0, 6]] += z
                continue
            kind, key = g.resolve(i, label)
            if kind == "known":
                key = g.points[key]
            out[[0, 6]] += alpha * rewards.get(edge, 0.0)
            if key in values:
                out += z * values[key]
                out[5] += (w - z) * values[key][5]
    return out


def root_vectors(g, values, gamma):
    return np.array(
        [row_vector(g, g.root, j, 0, values, gamma) for j in range(len(g.rows[g.root]))]
    )


def weights(g, parent, selected, counts):
    projection = Projection(g.law_view(), parent.exp)
    for i, k in enumerate(g.points):
        j = parent.point_ix.get(projection.mapped[i])
        if j not in selected or parent.dead(j) or g.dead(i):
            continue
        match, conf = regression._match(
            projection, g, i, parent.rows[j][selected[j]], CFG.law_tau
        )
        if match is None:
            continue
        w = uncertainty.gain(
            g.variance.get(k, CFG.unknown_std**2),
            CFG.scale_decay**2 * parent.variance[parent.points[j]],
            CFG.scale_decay * parent.read(j) - g.read(i),
            conf,
            counts[k],
            CFG,
        )
        yield k, parent.points[j], w


def replay(frames, top, gamma, full):
    """每个层级前缀都从相同的本轮本层表起算，不触碰规划器实际数值表。"""
    p = SimpleNamespace(c=CFG, memory=True, metrics=Counter())
    parent = None
    previous = {}
    selected = {}
    data = []
    for level in range(top, -1, -1):
        frame = frames[level]
        g = clone(frame["base"])
        c = frame["chain"]
        if full:
            vectors = {k: old_vector(v) for k, v in g.store.items()}
            gains = {}
            if parent is not None:
                for k, pk, w in weights(g, parent, selected, frame["counts"]):
                    gains[k] = w
                    vectors[k] = (1 - w) * vectors.get(
                        k, old_vector(0.0)
                    ) + w * CFG.scale_decay * previous[pk]
        if parent is not None:
            regression._inherit(p, g, parent, selected, frame["counts"])
        selected = {}
        n_hist = 0
        sum_hist = 0.0
        for layer in reversed(c["paths"]):
            for i in layer:
                k = g.points[i]
                assigned = g.assigned(i)
                j = uncertainty.backup(g, i, CFG, gamma)
                selected[i] = j
                if not full:
                    continue
                mix = CFG.value_fusion_p if assigned else 0.0
                if g.dead(i):
                    vectors[k] = old_vector(0.0)
                    continue
                q = row_vector(g, i, j, level, vectors, gamma)
                # row_vector 读取赋值前的独立通道表，即使当前节点被后继引用，也保留原更新次序。
                v = (1 - mix) * q + mix * vectors.get(k, old_vector(0.0))
                if frame["base"].assigned(i):
                    share = mix * (1 - gains.get(k, 0.0))
                    v[6] = (v[6] - share * frame["base"].read(i)) / (1 - share)
                    n_hist += 1
                    sum_hist += share
                assert abs(v[0] - g.read(i)) < TOL, (level, i, v[0], g.read(i))
                vectors[k] = v
        if full:
            assert g.store == frame["end"] and g.variance == frame["variance"]
            previous = vectors
            data.append(
                dict(
                    n=len(selected),
                    hist=n_hist,
                    old_share=sum_hist,
                    incoming=len(gains),
                    gain=sum(gains.values()),
                    root=vectors[g.points[g.root]].tolist(),
                )
            )
        parent = g
    q = uncertainty.estimates(g, g.root, CFG, gamma)
    if not full:
        return q.tolist()
    result = root_vectors(g, vectors, gamma)
    assert np.max(abs(result[:, 0] - q)) < TOL
    # 提交时只更新实际回传的格点。其他持久值属于本轮开始前的历史。
    values = {
        k: vectors[k] if k in frames[0]["backed"] else old_vector(v)
        for k, v in frames[0]["commit"].items()
    }
    after = root_vectors(g, values, gamma)
    assert np.max(abs(after[:, 0] - frames[0]["q"])) < TOL
    return q.tolist(), data[::-1], after.tolist()


def summarize(frames, ref, gamma):
    graphs = [z["base"] for z in frames]
    chains = [z["chain"] for z in frames]
    scales = [mass(g, c) for g, c in zip(graphs, chains, strict=True)]
    edges = []
    for i in range(len(graphs) - 1):
        edge = projection(graphs[i], chains[i], graphs[i + 1], chains[i + 1])
        assert abs(edge["absent"] + edge["switched"] + edge["kept"] - scales[i]["fail"]) < TOL
        edges.append(edge)
    fine = graphs[0]
    launch_mass = [launch(fine, chains[0], j) for j in range(len(fine.rows[fine.root]))]
    assert abs(launch_mass[scales[0]["selected"]]["hit"] - scales[0]["fail"]) < TOL
    variants = [replay(frames, tier, gamma, False) for tier in range(len(graphs) - 1)]
    final, data, values = replay(frames, len(graphs) - 1, gamma, True)
    variants.append(final)
    assert np.max(abs(np.subtract(variants[0], ref["local"]))) < TOL
    assert np.max(abs(np.subtract(final, ref["backup"]))) < TOL
    return dict(
        scales=scales,
        edges=edges,
        launch=[r["hit"] for r in launch_mass],
        launch_unknown=[r["unknown"] for r in launch_mass],
        launch_depth=[r["depth"] for r in launch_mass],
        retained=[retained(frames[0], j, gamma) for j in range(len(launch_mass))],
        prefix=variants,
        transfer=data,
        values=values,
    )


class Audit(Observer):
    def __init__(self, p):
        super().__init__(p)
        self.records = []
        p.memory.frames = {}

    def finish(self):
        if self.pending is None:
            return
        g = self.pending
        super().finish()
        row = self.rounds[-1]
        frames = [self.p.memory.frames.pop(obj) for obj in self.levels]
        frames[0].update(commit=g.store.copy(), q=row["q"])
        self.records.append(summarize(frames, row, self.p.layer_decay))

    def __call__(self, levels, graph, phase):
        super().__call__(levels, graph, phase)
        if phase == "0":
            self.levels = levels
            self.p.memory.frames[graph].update(
                end=graph.store.copy(), variance=graph.variance.copy()
            )


def verify_rounds(actual, saved):
    # 概率字典的集合遍历次序可能改变标准差末位。其余字段仍逐位核对。
    for a, b in zip(actual, saved, strict=True):
        assert a.keys() == b.keys()
        for k in ("std", "score"):
            assert np.max(abs(np.subtract(a[k], b[k]))) < 1e-14
            assert np.array_equal(
                np.argsort(a[k], kind="stable"), np.argsort(b[k], kind="stable")
            )
        assert _digest({k: v for k, v in a.items() if k not in ("std", "score")}) == _digest(
            {k: v for k, v in b.items() if k not in ("std", "score")}
        )


def trace(g, c):
    ref = read(target(PREVIOUS, g, c))
    assert asdict(CFG) == read(PREVIOUS / "config.json.gz")
    env = Buffer(c)
    p = Planner(env, CFG)
    assert type(p.memory) is MultiscaleMemory and not p.memory.local
    p.memory = Recorder()
    rows = []
    steps = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "audit.gz", source=checkpoint(g)) as (info, _),
    ):
        assert info["loaded"] and info["before"]["state_sha256"] == ref["main"]["source"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(node, node.visits.clone(), node.returns.clone()) for node in p.tree.values()]
        p.branch += 1
        while env.steps < env.limit and not env.event(env.s):
            observer = Audit(p)
            p.observe_backup = observer
            d = p.plan()
            observer.finish()
            del p.observe_backup
            for record, r in zip(observer.rounds, d.passes, strict=True):
                record["depths"] = r["depths"]
            verify_rounds(observer.rounds, ref["trace"][env.steps])
            rows.append(observer.records)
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
    assert _digest(main) == _digest(ref["main"])
    return dict(case=c, stream=g, main=_digest(main), source=main["source"], trace=rows)


def job(spec):
    folder, g, c = spec
    path = target(folder, g, c)
    if not path.exists():
        r = trace(g, c)
        _save(path, r)
        print(g, c, len(r["trace"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for g, c in GROUPS]))

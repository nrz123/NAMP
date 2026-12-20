"""R168 只读追踪两套价值表，按原始更新次序计算失败贡献。"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.arrival_audit import ARCHIVE as PRIOR
from experiments.arrival_audit import CAP, OLD, previous, treatment
from experiments.failure_trace import launch, old_vector, root_vectors, row_vector
from experiments.horizon_audit import CFG, SETTINGS, STEP, Meter, checkpoint, command, read
from namp import policy, uncertainty
from namp.graph import FAIL, event_of
from namp.inheritance import MultiscaleMemory
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from namp.trajectory import stage

ARCHIVE = PRIOR.parent / "portability168"
NEW = range(168101, 168133)
WATCH = range(7, 11)
ARMS = "AC"


def old_removed(v, old, share):
    return (v - share * old) / (1 - share)


def addresses(g, r, backed, dates):
    out = []
    for group, law in enumerate((r.prob, r.validation)):
        for (label, h), mass in law.items():
            assert h == 1
            if event_of(label) is not None:
                out.append([group, mass, "event", None, None, None])
                continue
            kind, k = g.resolve(g.root, label)
            if kind == "known":
                k = g.points[k]
            assert (k in g.store) == (k in dates)
            assert k not in backed or kind == "known"
            out.append([group, mass, kind, k, dates.get(k), g.store.get(k)])
    return out


class Ledger(MultiscaleMemory):
    def __init__(self):
        super().__init__()
        self.dates = {}
        self.active = False

    def start(self, t):
        self.t = t
        self.active = t in WATCH
        self.next_level = 3
        self.logs = []
        self.full = {}
        self.independent = {}

    def prepare(self, p, g, chain, counts):
        if self.active:
            self.level = self.next_level
            self.next_level = (self.level - 1) % 4
            assert (g.source_exp is None) == (self.level == 0)
            grid = g.cache_key
            # 每次真实决策前已经存在的数值作为不拆分的初值。
            tab = self.independent.setdefault(
                grid, {k: old_vector(x) for k, x in self.local.get(grid, {}).items()}
            )
            self.frozen = tab.copy()
            self.vec = self.frozen.copy()
            self.local_vec = tab
            self.gains = {}
            self.chain = chain
            if g.source_exp is None:
                self.prior = uncertainty.estimates(g, g.root, CFG, p.layer_decay)
        return super().prepare(p, g, chain, counts)

    def commit(self, p, g, backed):
        if g.source_exp is None:
            for k in backed:
                self.dates[k] = (self.t, len(self.logs) + 1 if self.active else 0)
        if self.active:
            self.parent = self.vec
            if g.source_exp is None:
                table = self.full
                if not table:
                    table.update(
                        {
                            k: old_vector(x)
                            for k, x in p.value_cache.get(g.cache_key, {}).items()
                        }
                    )
                table.update({k: self.vec[k] for k in backed})
                before = uncertainty.estimates(g, g.root, CFG, p.layer_decay)
        super().commit(p, g, backed)
        if self.active and g.source_exp is None:
            gamma = p.layer_decay
            assert table.keys() == g.store.keys()
            v = root_vectors(g, table, gamma)
            q = uncertainty.estimates(g, g.root, CFG, gamma)
            assert np.max(abs(v[:, 0] - q)) < 1e-9
            missing = policy.root_missing(g)
            score, log = uncertainty.adjust(p, g, q - gamma * np.asarray(missing))
            f = int(self.chain["selected"][g.root])
            rows = []
            for j, r in enumerate(g.rows[g.root]):
                edges = addresses(g, r, backed, self.dates)
                rows.append(
                    dict(
                        action=r.action,
                        edges=edges,
                        prior=self.prior[j],
                        backup=before[j],
                        q=q[j],
                        fail=v[j, 1:5],
                        undiscount=v[j, 5],
                        unmixed=v[j, 6],
                        missing=missing[j],
                        std=log["std"][j],
                        score=score[j],
                        **launch(g, self.chain, j),
                    )
                )
            assert abs(rows[f]["hit"] - self.chain["events"].get(FAIL, 0)) < 1e-9
            self.logs.append(dict(forward=f, rows=rows))

    @contextmanager
    def tracing(self):
        backup0 = uncertainty.backup
        inherit0 = uncertainty.inherit

        def backup(g, i, cfg, decay, local=False):
            if not self.active:
                return backup0(g, i, cfg, decay, local)
            k = g.points[i]
            values = self.local_vec if local else self.vec
            old = values.get(k, old_vector(0.0))
            mix = cfg.value_fusion_p if g.assigned(i) else 0.0
            j = backup0(g, i, cfg, decay, local)
            if local and g.rows[i][j].inferred:
                return j
            if g.dead(i):
                v = old_vector(0.0)
            else:
                q = row_vector(g, i, j, self.level, values, decay)
                v = (1 - mix) * q + mix * old
                if k in self.frozen:
                    share = mix * (1 - (0 if local else self.gains.get(k, 0.0)))
                    v[6] = old_removed(v[6], self.frozen[k][6], share)
            assert abs(v[0] - g.read(i)) < 1e-9, (v, g.read(i), self.level)
            values[k] = v
            return j

        def inherit(p, g, i, parent, j, confidence, count):
            if self.active:
                k = g.points[i]
                w = uncertainty.gain(
                    g.variance.get(k, CFG.unknown_std**2),
                    CFG.scale_decay**2 * parent.variance[parent.points[j]],
                    CFG.scale_decay * parent.read(j) - g.read(i),
                    confidence,
                    count,
                    CFG,
                )
                self.gains[k] = w
                self.vec[k] = (1 - w) * self.vec.get(
                    k, old_vector(0.0)
                ) + w * CFG.scale_decay * self.parent[parent.points[j]]
            inherit0(p, g, i, parent, j, confidence, count)
            if self.active:
                assert abs(self.vec[k][0] - g.read(i)) < 1e-9

        with (
            patch.object(uncertainty, "backup", backup),
            patch.object(uncertainty, "inherit", inherit),
        ):
            yield


def baseline(g, c, a):
    return next(
        r
        for r in read(PRIOR / f"batch_{(c - 166101) // 4:02}.json.gz")
        if (r["case"], r["stream"], r["arm"]) == (c, g, a)
    )


def run(g, c, a):
    cold = c in OLD
    assert asdict(CFG) == read(SETTINGS / "config.json.gz")
    if cold:
        ref = baseline(g, c, a)
        if ref.get("skipped"):
            return ref
    env = Meter(c)
    env.limit_calls = CAP
    p = Planner(env, CFG)
    mem = p.memory = Ledger()
    steps = []
    audits = []
    assert env.calls == 45 and not p.c.use_b
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
        treatment(a),
        mem.tracing(),
    ):
        assert info["loaded"]
        old = _digest(p.C.checkpoint_weights())
        tree = [(n, n.visits.clone(), n.returns.clone()) for n in p.tree.values()]
        p.branch += 1
        source = info["before"]["state_sha256"]
        if cold:
            for step in previous(g, c)["main"]["steps"][: STEP - 1]:
                assert env.step(step["action"]).tolist() == step["state"]
        while env.steps < env.limit and not env.event(env.s):
            start = env.calls - env.steps if steps else 0
            env.limit_calls = start + CAP
            mem.start(env.steps + 1)
            d = p.plan()
            cost = env.calls - env.steps - start
            assert all(r["search"] and r["priors"] == 3 for r in d.passes)
            paths = [r["path"] for r in d.passes]
            if mem.active:
                logs = mem.logs
                for item, report in zip(logs, d.passes, strict=True):
                    assert [r["missing"] for r in item["rows"]] == report["missing"]
                    item["target"] = report["target"]
                    item["path"] = report["path"]
                assert [(r["action"], r["score"]) for r in logs[-1]["rows"]] == d.candidates
                audits.append(
                    dict(
                        step=env.steps + 1,
                        state=env.s.tolist(),
                        action=d.action,
                        logs=logs,
                        cost=cost,
                    )
                )
            if cold:
                check = ref["record"]
                assert (
                    source == ref["source"]
                    and cost == ref["calls"]
                    and list(d.action) == check["action"]
                )
                assert _digest(d.candidates) == _digest(check["scores"])
                assert paths == [[z["exp"] for z in v[1:]] for v in check["graphs"]]
                for item, v in zip(logs, check["graphs"], strict=True):
                    assert (
                        command(item["rows"][item["forward"]]["action"])
                        == v[0]["origin"][v[0]["root"]]
                    )
                break
            p.execute(d)
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=stage(env),
                    paths=paths,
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
        arm=a,
        steps=steps,
        audits=audits,
        calls=env.calls - env.steps,
        source=source,
    )


def job(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    try:
        r = run(g, c, a)
        _save(path, r)
        print(g, c, a, len(r.get("steps", [])), flush=True)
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
                job,
                [
                    (args.folder, g, c, a)
                    for pair in zip(OLD, NEW, strict=True)
                    for c in pair
                    for g in "ab"
                    for a in ARMS
                ],
            )
        )

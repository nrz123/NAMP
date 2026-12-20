"""R169 只读分解细层逆向评分，记录本层历史最后一次写入时的实际状态。"""

import argparse
import csv
from collections import Counter
from math import sqrt
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import inheritance_audit as study
from experiments.inheritance_audit import ARCHIVE as PRIOR
from experiments.inheritance_audit import ARMS, CFG, command
from namp import policy, uncertainty
from namp.graph import FAIL, event_of
from namp.training import _save

NEW = range(169101, 169133)
ARCHIVE = PRIOR.parent / "portability169"


def old_cases():
    with (PRIOR / "paths.csv").open() as f:
        return [
            (r["stream"], int(r["case"]), "C")
            for r in csv.DictReader(f)
            if int(r["case"]) < 168000 and float(r["hit"]) > 0
        ]


# 五项依次为本轮细层的奖励、成本、失败、独立旧值与本轮粗层注入。另存旧值的线性系数。
def combine(parts):
    v = np.zeros(5)
    terms = Counter()
    for w, (x, src) in parts:
        v += w * x
        for key, z in src.items():
            terms[key] += w * z
    return v, terms


def candidate(g, i, r, banks, gamma):
    x = np.array([0.0, -r.cost, 0.0, 0.0, 0.0])
    parts = [(1.0, (x, {}))]
    for law, rewards in ((r.prob, r.rewards), (r.validation, r.validation_rewards)):
        for edge, m in law.items():
            lab, h = edge
            assert h == 1
            if event_of(lab) is not None:
                if event_of(lab) == FAIL:
                    x[2] -= 0.5 * gamma * m
                continue
            x[0] += 0.5 * rewards.get(edge, 0.0)
            kind, k = g.resolve(i, lab)
            if kind == "known":
                k = g.points[k]
            if k in banks:
                parts.append((0.5 * gamma * m, banks[k]))
    return combine(parts)


class Capture(study.Ledger):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.writer = {}
        self.snapshots = {}

    def prepare(self, p, g, chain, counts):
        self.planner = p
        if g.source_exp is None:
            self.frame = p.boundary.frame
            self.sources = {k: self.origin(g, i) for i, k in enumerate(g.points)}
            if self.active:
                self.nodes = []
                self.banks = {}
                for k, v in self.local.get(g.cache_key, {}).items():
                    self.banks[k] = (np.array([0.0, 0.0, 0.0, v, 0.0]), {k: 1.0})
                self.old = self.local.get(g.cache_key, {})
        return super().prepare(p, g, chain, counts)

    def origin(self, g, i):
        if self.arm == "A":
            return None
        assert len(g.groups[i]) == 1
        return tuple(self.planner.boundary._states[g.groups[i][0]])

    def commit(self, p, g, backed):
        if g.source_exp is None:
            if self.active:
                self.snapshots[self.t, len(self.logs) + 1] = self.nodes
            for key in backed:
                self.writer[key] = (
                    self.t,
                    len(self.logs) + 1 if self.active else 0,
                    self.sources[key],
                )
        super().commit(p, g, backed)

    def hooks(self):
        original = uncertainty.backup
        inherit0 = uncertainty.inherit

        def backup(g, i, cfg, decay, local=False):
            if local or not self.active:
                return original(g, i, cfg, decay, local)
            if g.source_exp is not None:
                j = original(g, i, cfg, decay, local)
                return j
            k = g.points[i]
            weight = cfg.value_fusion_p if g.assigned(i) else 0.0
            prior = self.banks.get(k, (np.zeros(5), {}))
            assert abs(sum(prior[0]) - g.read(i)) < 1e-9
            detailed = len(self.chain["paths"]) > 1 and i in self.chain["paths"][1]
            if detailed:
                q = uncertainty.estimates(g, i, cfg, decay)
                rows = []
                vec = []
                for j, r in enumerate(g.rows[i]):
                    x, terms = candidate(g, i, r, self.banks, decay)
                    assert abs(sum(x) - q[j]) < 1e-9
                    vec.append((x, terms))
                    writers = []
                    for point, z in terms.items():
                        if z > 0:
                            writers.append([point, z, self.old[point], *self.writer[point]])
                    std = sqrt(uncertainty.variance(g, i, j, cfg, decay))
                    rows.append(
                        dict(
                            action=r.action[0],
                            parts=x.tolist(),
                            q=q[j],
                            std=std,
                            score=q[j] - cfg.risk_weight * std,
                            missing=policy.unassigned_mass(g, i, r),
                            writers=writers,
                        )
                    )
            j = original(g, i, cfg, decay, local)
            if detailed:
                assert j == max(range(len(rows)), key=lambda a: rows[a]["score"])
                self.nodes.append(
                    dict(
                        point=k,
                        source=self.sources[k],
                        forward=int(self.chain["selected"][i]),
                        pick=j,
                        rows=rows,
                    )
                )
                fresh = vec[j]
            else:
                fresh = candidate(g, i, g.rows[i][j], self.banks, decay)
            value = combine([(1 - weight, fresh), (weight, prior)])
            assert abs(sum(value[0]) - g.read(i)) < 1e-9
            self.banks[k] = value
            return j

        def inherit(p, g, i, parent, j, confidence, count):
            if self.active and g.source_exp is None:
                k = g.points[i]
                w = uncertainty.gain(
                    g.variance.get(k, CFG.unknown_std**2),
                    CFG.scale_decay**2 * parent.variance[parent.points[j]],
                    CFG.scale_decay * parent.read(j) - g.read(i),
                    confidence,
                    count,
                    CFG,
                )
                target = CFG.scale_decay * parent.read(j)
                old = self.banks.get(k, (np.zeros(5), {}))
                self.banks[k] = combine(
                    [(1 - w, old), (w, (np.array([0.0, 0.0, 0.0, 0.0, target]), {}))]
                )
            inherit0(p, g, i, parent, j, confidence, count)

        return backup, inherit


def run(g, c, a):
    mem = Capture(a)
    backup, inherit = mem.hooks()
    with (
        patch.object(study, "Ledger", lambda: mem),
        patch.object(uncertainty, "backup", backup),
        patch.object(uncertainty, "inherit", inherit),
    ):
        result = study.run(g, c, a)
    items = []
    for z in result.pop("audits"):
        logs = z["logs"]
        final = command(z["action"])
        idx = [
            i
            for i, r in enumerate(logs, 1)
            if command(r["rows"][r["forward"]]["action"]) == final
        ]
        last = idx[-1] if idx else 0
        data = dict(
            step=z["step"],
            state=z["state"],
            action=z["action"],
            it=last,
            n=len(logs),
            cost=z["cost"],
            hit=None,
            nodes=[],
        )
        if last:
            r = logs[last - 1]
            data.update(
                hit=r["rows"][r["forward"]]["hit"], nodes=mem.snapshots[z["step"], last]
            )
        items.append(data)
    result.update(items=items, h=mem.frame.h, origin=mem.frame.origin)
    return result


def job(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    try:
        r = run(g, c, a)
        _save(path, r)
        print(g, c, a, len(r["steps"]), flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(
            pool.imap_unordered(
                job,
                [
                    (args.folder, *x)
                    for x in old_cases() + [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
                ],
            )
        )

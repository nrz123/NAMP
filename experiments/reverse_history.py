"""对确定性 C 组另外重跑，分解细尺度独立表每次写入的历史来源。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import inheritance_audit as study
from experiments.reverse_audit import ARCHIVE, NEW, old_cases
from namp import uncertainty
from namp.graph import FAIL, event_of
from namp.training import _digest, _save


# 通道为折扣后奖励、成本、失败、未赋值停止质量、失败停止质量、时域结束质量、平均推演长度。
def trace_row(r, g, i, tab, gamma, t, limit):
    vec = np.array([0.0, -r.cost, 0.0, 0.0, 0.0, 0.0, 1.0])
    if g.dead(i):
        assert t == limit
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert r.prob == r.validation and len(r.prob) == 1
    for edge, w in r.prob.items():
        lab, h = edge
        assert h == 1 and w == 1
        if event_of(lab) == FAIL:
            vec[2] = -gamma
            vec[4] = 1
            continue
        assert event_of(lab) is None
        vec[0] += r.rewards.get(edge, 0.0)
        kind, k = g.resolve(i, lab)
        if kind == "known":
            k = g.points[k]
        if k not in tab:
            vec[5 if t + 1 == limit else 3] = 1
        else:
            vec[:3] += gamma * tab[k][:3]
            vec[3:] += tab[k][3:]
    return vec


def collect(g, c):
    mem = study.Ledger()
    backup0 = uncertainty.backup
    table = {}
    writes = {}

    def track(graph, i, cfg, decay, local=False):
        if not local or graph.source_exp is not None:
            return backup0(graph, i, cfg, decay, local)
        k = graph.points[i]
        p = cfg.value_fusion_p if graph.assigned(i) else 0
        assert graph.assigned(i) == (k in table)
        old = table.get(k, np.zeros(7))
        j = backup0(graph, i, cfg, decay, local)
        src = tuple(mem.env_ref._states[graph.groups[i][0]])
        vec = trace_row(graph.rows[i][j], graph, i, table, decay, src[2], mem.env_ref.env.limit)
        table[k] = p * old + (1 - p) * vec
        assert abs(sum(table[k][:3]) - graph.read(i)) < 1e-9
        assert abs(sum(table[k][3:6]) - 1) < 1e-9
        writes[mem.t, len(mem.logs) + 1 if mem.active else 0, k] = [src, table[k].tolist()]
        return j

    prep = mem.prepare

    def prepare(p, graph, chain, counts):
        mem.env_ref = p.boundary
        return prep(p, graph, chain, counts)

    with (
        patch.object(study, "Ledger", lambda: mem),
        patch.object(uncertainty, "backup", track),
        patch.object(mem, "prepare", prepare),
    ):
        result = study.run(g, c, "C")
    batch = 8 if c not in NEW else (c - 169101) // 4
    ref = next(
        x
        for x in study.read(ARCHIVE / f"batch_{batch:02}.json.gz")
        if (x["stream"], x["case"], x["arm"]) == (g, c, "C")
    )
    assert _digest({k: result[k] for k in ("steps", "source", "calls")}) == _digest(
        {k: ref[k] for k in ("steps", "source", "calls")}
    )
    out = []
    for z in ref["items"]:
        for node in z["nodes"]:
            for j, r in enumerate(node["rows"]):
                for point, weight, value, t, it, src in r["writers"]:
                    source, v = writes[t, it, tuple(point)]
                    assert tuple(src) == source and abs(sum(v[:3]) - value) < 1e-9
                    out.append([z["step"], node["point"], j, point, weight, v])
    return out


def job(args):
    folder, g, c = args
    path = folder / f"{g}_{c}.json.gz"
    if path.exists():
        return
    _save(path, collect(g, c))
    print(g, c, flush=True)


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
                [(args.folder, g, c) for g, c, _ in old_cases()]
                + [(args.folder, g, c) for c in NEW for g in "ab"],
            )
        )

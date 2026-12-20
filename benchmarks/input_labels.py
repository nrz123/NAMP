"""只比较同任务、同一训练流、同尺度、同一对实际方向的跨回合标签。"""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import torch
from scipy.sparse import csr_matrix

from experiments.diverse import read
from experiments.input_replay import PRIOR
from experiments.ranking import CFG, STREAMS, TASKS
from namp.attention import AttentionPriorC
from namp.training import _digest


def vector(matrix):
    """坐标作为键，质量为值。只取概率行，尺度和候选输出另行精确匹配。"""
    return {tuple(row[:-1]): row[-1] for row in matrix if row[-1] > 0}


def overlap(x, y):
    # 两个稀疏质量向量的 Sørensen 相似度，既保留位置也保留总质量差异。
    total = sum(x.values()) + sum(y.values())
    if not total:
        return None
    return 2 * sum(min(mass, y.get(k, 0)) for k, mass in x.items()) / total


def canonical(r):
    """方向次序反转时，同时翻转标签符号。融合方向的槽位权重也必须一致。"""

    def key(name, weight):
        return tuple(r[name]), tuple(r[weight])

    a, b = key("direction", "target"), key("alternative", "other")
    assert a != b
    return tuple(sorted((a, b))), r["gap"] if a < b else -r["gap"]


def context(r):
    scale = tuple(tuple(row) for row in r["matrix"] if row[-1] < 0)
    return r["task"], r["stream"], scale, tuple(r["heads"]), canonical(r)[0]


@torch.no_grad()
def encode(rows, t, g):
    """在同一个末态 C 下读取输出层之前的表征，避免比较不同版本网络的向量。"""
    net = AttentionPriorC(3, CFG.c_window, CFG.seed)
    net.restore_weights(read(PRIOR / g / t / "learner.json.gz")["weights"])
    embeddings = []

    def record(module, args):
        embeddings.append(args[0].numpy().copy())

    handle = net.out.register_forward_pre_hook(record)
    for r in rows:
        net(csr_matrix(r["matrix"]), heads=torch.tensor(r["heads"]))
    handle.remove()
    return embeddings


def verify(rows, t, g):
    logs = read(PRIOR / g / t / "train.json.gz")
    index = {
        (case, p["step"]): p
        for case, r in zip(STREAMS[g], logs, strict=True)
        for p in r["windows"][0]["pairs"]
    }
    assert len(rows) == len(index)
    for r in rows:
        p = index.pop((r["case"], r["step"]))
        assert (r["task"], r["stream"]) == (t, g)
        assert all(r[k] == p[k] for k in ("gap", "gaps", "direction", "alternative", "level"))
        assert r["matrix"][-1][-1] == -1 and all(v[-1] > 0 for v in r["matrix"][:-1])
        assert len(r["heads"]) == len(r["target"]) == len(r["other"])


def conflicts(rows):
    groups = defaultdict(list)
    records = []
    for t in TASKS:
        for g in STREAMS:
            batch = [r for r in rows if (r["task"], r["stream"]) == (t, g)]
            verify(batch, t, g)
            for r, z in zip(batch, encode(batch, t, g), strict=True):
                key = context(r)
                pair, gap = canonical(r)
                idx = len(records)
                mass = vector(r["matrix"])
                valid = abs(gap) > CFG.rank_min
                records.append(
                    dict(
                        id=idx,
                        task=t,
                        stream=g,
                        case=r["case"],
                        step=r["step"],
                        iteration=r["iteration"],
                        depth=r["depth"],
                        points=len(mass),
                        matrix_id=_digest(r["matrix"]),
                        stratum=_digest(key),
                        left=pair[0][0],
                        right=pair[1][0],
                        gap=gap,
                        valid=int(valid),
                    )
                )
                if valid:
                    groups[key].append((idx, mass, z, gap))
    pairs = []
    for group in groups.values():
        for (i, x, z, a), (j, y, w, b) in combinations(group, 2):
            r, s = records[i], records[j]
            if r["case"] == s["case"]:
                continue
            root = (0, 0, 0)
            tail = overlap(
                {k: v for k, v in x.items() if k != root},
                {k: v for k, v in y.items() if k != root},
            )
            pairs.append(
                dict(
                    task=r["task"],
                    stream=r["stream"],
                    i=i,
                    j=j,
                    exact=int(r["matrix_id"] == s["matrix_id"]),
                    same_pass=int(
                        r["iteration"] == s["iteration"] and r["depth"] == s["depth"]
                    ),
                    overlap=round(overlap(x, y), 10),
                    tail=round(tail, 10) if tail is not None else None,
                    cosine=round(float(z @ w / (np.linalg.norm(z) * np.linalg.norm(w))), 10),
                    opposite=int(a * b < 0),
                    min_gap=min(abs(a), abs(b)),
                )
            )
    return records, pairs


def thresholds(records, pairs):
    """各比较对共享标签。参照值为每个可比组内随机置换标签的解析期望。"""
    counts = defaultdict(Counter)
    for r in records:
        if r["valid"]:
            counts[r["stratum"]][r["gap"] > 0] += 1
    for name, predicate in [
        ("all", lambda p: True),
        ("exact", lambda p: p["exact"]),
        ("overlap_90", lambda p: p["overlap"] >= 0.9),
        ("overlap_80", lambda p: p["overlap"] >= 0.8),
        ("overlap_60", lambda p: p["overlap"] >= 0.6),
        ("tail_80", lambda p: p["tail"] is not None and p["tail"] >= 0.8),
        ("cosine_99", lambda p: p["cosine"] >= 0.99),
        ("cosine_95", lambda p: p["cosine"] >= 0.95),
        ("cosine_99_same_pass", lambda p: p["cosine"] >= 0.99 and p["same_pass"]),
        ("cosine_99_large", lambda p: p["cosine"] >= 0.99 and p["min_gap"] >= CFG.rank_scale),
    ]:
        selected = [p for p in pairs if predicate(p)]
        expected = []
        for p in selected:
            ct = counts[records[p["i"]]["stratum"]]
            n = sum(ct.values())
            expected.append(2 * ct[True] * ct[False] / (n * (n - 1)))
        yield dict(
            filter=name,
            pairs=len(selected),
            labels=len({p[k] for p in selected for k in ("i", "j")}),
            opposite=sum(p["opposite"] for p in selected),
            shuffled_mean=sum(expected) / len(expected) if expected else None,
        )

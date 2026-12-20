"""只作补充诊断。训练和测试严格按整组种子隔离，比较覆盖全部方向后的信息价值。"""

import numpy as np

from benchmarks.input_probe import MAIN, PENALTY, design, residual
from experiments.input_trials import CASES
from experiments.ranking import CFG


def full_pairs(rows, train):
    """每个训练状态最多贡献一份权重。比较同一状态和同一扰动上的十方向两两差。"""
    indices, diffs, gaps = [], [], []
    for i in np.flatnonzero(train):
        r = rows[i]
        for j in range(10):
            for k in range(j):
                gap = r["q"][j] - r["q"][k]
                if abs(gap) <= CFG.rank_min:
                    continue
                diff = np.zeros(10)
                diff[r["heads"][j]] = 1
                diff[r["heads"][k]] = -1
                indices.append(i)
                diffs.append(diff)
                gaps.append(gap)
    return np.array(indices), np.array(diffs), np.array(gaps)


def heldout(rows, evaluate, matrix):
    logits = np.array([r["logits"] for r in rows])
    for case in CASES:
        train = np.array([r["case"] != case for r in rows])
        indices, diff, gap = full_pairs(rows, train)
        assert train.sum() == 42 and train[indices].all()
        blocks = matrix(rows, train)
        weights = abs(gap) / (CFG.rank_scale + abs(gap)) / 45
        for model, subset in MAIN.items():
            x = design(blocks, subset)
            b = residual(x[indices], logits[indices], diff, gap, weights, PENALTY)
            for i in np.flatnonzero(~train):
                r = rows[i]
                for scope, result in evaluate(r, x[i] @ b):
                    yield dict(scope=scope, model=model, task=r["task"], case=case, **result)


def diagnostics(rows, evaluate, matrix, summarize):
    preds = list(heldout(rows, evaluate, matrix))
    table = []
    for scope in ("new", "tree"):
        for model in MAIN:
            data = [r for r in preds if r["scope"] == scope and r["model"] == model]
            assert len(data) == len(rows)
            table.append(summarize(data, scope=scope, model=model))
    return table, [dict(p, success=p.get("success")) for p in preds]


def limits(rows):
    """PUCT 同分才读取先验。给出对所有可能先验的样本内最小损失。"""
    for r in rows:
        scores, q = np.array(r["scores"]), r["q"]
        allowed = scores == scores.max()
        yield dict(
            task=r["task"],
            case=r["case"],
            choices=int(allowed.sum()),
            best_allowed=int(q.max() - q[allowed].max() <= CFG.rank_min),
            loss_floor=q.max() - q[allowed].max(),
            spread=np.ptp(q),
            best_safe=max(r["success"]),
            any_safe_allowed=max(np.array(r["success"])[allowed]),
        )

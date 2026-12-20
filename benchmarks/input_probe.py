"""冻结已有 C 表征，用共享的成对逻辑回归比较输入信息。只写离线预测，不更新 C 或树。"""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

# D 格内位置，V 已有价值，A 终止锚点和沿途奖励，U 价值不确定度。
MAIN = dict(C0="", C1="D", C2="DV", C3="DA", C4="DVAU")
AXES = "DVAU"
SUBSETS = ["".join(s) for i in range(5) for s in combinations(AXES, i)]
PENALTY = 10.0


def groups(snapshot):
    """以首达质量作描述统计的权重，保留根、均值、离散程度和与位置的协变。"""
    pts = snapshot["points"]
    xyz = np.array([p["loc"] for p in pts])
    mass = np.array([p["mass"] for p in pts])
    (root,) = np.flatnonzero((xyz == 0).all(axis=1))
    w = mass / mass.sum()
    pos = np.tanh(xyz / 4.0)

    def describe(vector):
        a = np.asarray(vector)
        avg = w @ a
        return np.r_[a[root], avg, np.sqrt(w @ (a - avg) ** 2), (w * (a - avg)) @ pos]

    value = describe([p["v"] for p in pts])
    known = describe([float(p["assigned"]) for p in pts])
    hint = describe([p["hint"] or 0.0 for p in pts])
    # 对未存方差单独记录缺失比例，避免和已知方差为零混淆。
    std = describe([np.sqrt(p["var"] or 0.0) for p in pts])
    edge = describe([np.sqrt(p["edge_var"]) for p in pts])
    coverage = w @ [float(p["var"] is not None) for p in pts]
    reward = describe([p["reward"] for p in pts])
    events = np.zeros((2, 6))
    for p in pts:
        for sign, prob, dst in p["events"]:
            a = events[int(sign > 0)]
            weight = p["mass"] * prob
            a[0] += weight
            if dst is not None:
                a[1] += weight
                a[2:5] += weight * np.tanh(np.asarray(dst) / 4)
                a[5] += weight / (1 + np.linalg.norm(dst))
    delta = np.asarray(snapshot["delta"])
    return dict(
        D=np.r_[delta, abs(delta)],
        V=np.r_[value, known, hint],
        E=events.ravel(),
        R=reward,
        U=np.r_[std, edge, coverage],
    )


def standardized(x, train):
    """只从训练集估计尺度。常量列也不能借助留出集产生区分能力。"""
    arr = np.asarray(x, dtype=float)
    sub = arr[train]
    std = sub.std(axis=0)
    z = (arr - sub.mean(axis=0)) / np.where(std > 1e-10, std, np.inf)
    return np.clip(z, -4, 4) / np.sqrt(max(1, np.sum(std > 1e-10)))


def design(blocks, subset):
    return np.column_stack([blocks["C"], *[blocks[k] for k in subset]])


def preference(r):
    """候选下标转换到稳定的 C 输出槽，同一个融合向量保持原始权重。"""
    diff = np.zeros(10)
    diff[r["heads"]] = np.subtract(r["target"], r["other"])
    return diff


def residual(x, logits, diff, gap, weights, penalty):
    """在共享的十个输出槽上拟合修正。先验 logits 固定，截距和特征一起正则化。"""
    sign = np.sign(gap)
    base = np.sum(logits * diff, axis=1)

    def objective(flat):
        b = flat.reshape(x.shape[1], diff.shape[1])
        margin = sign * (base + np.sum((x @ b) * diff, axis=1))
        cost = weights @ np.logaddexp(0, -margin) + penalty * (flat @ flat) / 2
        scale = -sign * weights * expit(-margin)
        grad = x.T @ (scale[:, None] * diff) + penalty * b
        return cost, grad.ravel()

    start = np.zeros(x.shape[1] * diff.shape[1])
    fit = minimize(
        objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-8}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.reshape(x.shape[1], diff.shape[1])


def order(logits, scores):
    """原评测树先按均值降序，同分按先验降序，再按原候选顺序。"""
    return np.lexsort((np.arange(len(scores)), -np.asarray(logits), -np.asarray(scores)))


def rank_metrics(values, ranking, eps=1e-6):
    q = np.asarray(values)
    loss = q.max() - q[ranking]
    return dict(
        top=int(loss[0] <= eps),
        hit5=int(loss[:5].min() <= eps),
        loss=loss[0],
        lost5=loss[:5].min(),
        selected=int(ranking[0]),
    )


def comparison(a, b, keys, n=10000):
    """配对差。以种子为整体重采样，绝不把同一个状态的十个方向算十次独立试验。"""
    diff = np.subtract(a, b)
    keys = np.asarray(keys)
    unique = np.unique(keys)
    total = np.array([diff[keys == i].sum() for i in unique])
    counts = np.array([(keys == i).sum() for i in unique])
    ix = np.random.default_rng(158).integers(len(unique), size=(n, len(unique)))
    boot = total[ix].sum(axis=1) / counts[ix].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        delta=diff.mean(),
        without_largest=np.delete(diff, np.argmax(abs(diff))).mean(),
        lo=lo,
        hi=hi,
        better=int(sum(diff < -1e-12)),
        worse=int(sum(diff > 1e-12)),
    )

"""比较训练方向的覆盖和复测次数。离线修正层始终从原有 C 的分数开始学习。"""

from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import softplus

from benchmarks.input_comparison import matrix
from benchmarks.input_probe import design
from experiments.ranking import CFG

PAIRS = np.array(list(combinations(range(10), 2)))
LEFT, RIGHT = PAIRS.T
REPEATS = 8
METHODS = ("top1", "even1", "top3", "even3", "wide1", "all1", "all3")
COST = dict(zip(METHODS, (2, 2, 6, 6, 6, 10, 30), strict=True))
MODELS = {
    "linear0": "",
    "linear3": "DVA",
    "mlp0": "",
    "mlp1": "D",
    "mlp2": "DV",
    "mlp3": "DVA",
    "mlp4": "DVAU",
}
EPOCHS = 80


def balanced(n, seed):
    """每五个状态用完一次十方向。三个配对互不重叠，首对与单对方案一致。"""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(n)
    out = np.empty((n, 3, 2), dtype=int)
    for start in range(0, n, 5):
        cycle = rng.permutation(10).reshape(5, 2)
        for k, i in enumerate(ids[start : start + 5]):
            out[i] = cycle[(k + 2 * np.arange(3)) % 5]
    return np.sort(out, axis=-1)


def labels(rows):
    """输出形状为 (方案×重复, 训练状态, 45 个方向对)。只在训练样本上调用。"""
    q = np.stack([r["q"] for r in rows])
    assert q.shape[1:] == (3, 10)
    single = q[:, 0, LEFT] - q[:, 0, RIGHT]
    mean = q.mean(axis=1)
    multi = mean[:, LEFT] - mean[:, RIGHT]
    top = np.sort([r["shortlist"][:2] for r in rows], axis=1)
    table = np.zeros((10, 10), int)
    table[LEFT, RIGHT] = np.arange(len(LEFT))
    top_index = table[top[:, 0], top[:, 1]]
    ix = np.arange(len(rows))
    dataset, stats = [], []
    for rep in range(REPEATS):
        choices = balanced(len(rows), 15901 + rep)
        indices = table[choices[:, :, 0], choices[:, :, 1]]
        for mode in METHODS:
            gap = multi if mode.endswith("3") else single
            mask = np.zeros_like(gap, dtype=bool)
            if mode.startswith("top"):
                mask[ix, top_index] = True
            elif mode.startswith("all"):
                mask[:] = True
            else:
                mask[ix[:, None], indices[:, : 3 if mode == "wide1" else 1]] = True
            valid = mask & (abs(gap) > CFG.rank_min)
            # 保持每个状态的比较总权重上限相同，不让 45 个相关标签等同 45 个状态。
            weight = valid * abs(gap) / (abs(gap) + CFG.rank_scale) / mask.sum(1, keepdims=True)
            dataset.append((np.sign(gap), weight))
            seen = np.bincount(PAIRS[np.nonzero(mask)[1]].ravel(), minlength=10)
            useful = np.bincount(PAIRS[np.nonzero(valid)[1]].ravel(), minlength=10)
            stats.append(
                dict(
                    mode=mode,
                    rep=rep,
                    cost=COST[mode],
                    pairs=int(mask.sum()),
                    effective=int(valid.sum()),
                    states=int(valid.any(1).sum()),
                    exposed=int(np.count_nonzero(seen)),
                    learnable=int(np.count_nonzero(useful)),
                    common=(seen[2] + seen[9]) / seen.sum(),
                    minimum=int(seen.min()),
                    maximum=int(seen.max()),
                )
            )
    signs, weights = zip(*dataset, strict=True)
    return torch.tensor(np.stack(signs)), torch.tensor(np.stack(weights)), stats


def fit(x, base, signs, weights, nonlinear):
    """批量拟合互不共享梯度的修正头。相同重复号在所有采样方式下共享初始随机数。"""
    n, dim = x.shape
    count = signs.shape[0]
    assert count == REPEATS * len(METHODS)
    x = torch.as_tensor(x, dtype=torch.float64)
    base = torch.as_tensor(base, dtype=x.dtype)
    b = torch.zeros(count, 24 if nonlinear else dim, 10, dtype=x.dtype, requires_grad=True)
    params = [b]
    if nonlinear:
        rng = np.random.default_rng(159)
        z = rng.normal(0, 0.5, (REPEATS, dim, 24)).repeat(len(METHODS), axis=0)
        a = torch.tensor(z, requires_grad=True)
        bias = torch.zeros(count, 1, 10, dtype=x.dtype, requires_grad=True)
        params.extend([a, bias])

    def forward():
        if nonlinear:
            return torch.tanh(x @ a) @ b + bias
        return x @ b

    opt = torch.optim.Adam(params, lr=0.01)
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        scores = base + forward()
        delta = scores[:, :n, LEFT] - scores[:, :n, RIGHT]
        data = (weights * softplus(CFG.rank_margin - signs * delta)).sum() / n
        loss = data + 0.0005 * sum(p.square().sum() for p in params)
        loss.backward()
        opt.step()
    with torch.no_grad():
        assert torch.isfinite(loss)
        return b.detach().numpy(), (
            a.detach().numpy(),
            bias.detach().numpy(),
        ) if nonlinear else None


def corrections(rows, train):
    """统一候选表，修正项按候选编号输出。按完整状态划分，不能拆分同一扰动或方向。"""
    assert len({tuple(r["heads"]) for r in rows}) == 1
    base = np.array([r["logits"][r["heads"]] for r in rows])
    signs, weights, stats = labels([r for r, use in zip(rows, train, strict=True) if use])
    blocks = matrix(rows, train)
    for model, subset in MODELS.items():
        x = design(blocks, subset)
        b, hidden = fit(x[train], base[train], signs, weights, model.startswith("mlp"))
        test = x[~train]
        if hidden is None:
            result = test @ b
        else:
            a, bias = hidden
            result = np.tanh(test @ a) @ b + bias
        yield model, result, stats


def native_updates(train, test):
    """原版 rank_pair 的短程续训对照。每个副本只看自己的任务和训练流，不写回原存档。"""
    from copy import deepcopy
    from types import SimpleNamespace

    from scipy.sparse import csr_matrix

    from benchmarks.input_dataset import load_net

    _, weights, _ = labels(train)
    units = {(r["task"], r["stream"]) for r in train}
    nets = {k: load_net(*k)[0] for k in units}
    template = torch.eye(10, dtype=torch.float64)

    # rank_pair 只需看到原矩阵、输出槽、目标方向和非零格点数，排除树更新。
    def record(r, j, k):
        return SimpleNamespace(
            features=SimpleNamespace(entries=r["snapshot"]["points"]),
            heads=torch.tensor(r["heads"]),
            matrix=csr_matrix(r["matrix"]),
            target=template[j],
            alternative=lambda: SimpleNamespace(target=template[k]),
        )

    for mode in ("top1", "even1", "top3", "even3", "wide1"):
        changes = []
        for mask in weights[METHODS.index(mode) :: len(METHODS)]:
            if changes and mode.startswith("top"):
                changes.append(changes[0])
                continue
            active = deepcopy(nets)
            for i, index in np.argwhere(mask.numpy() > 0):
                r = train[i]
                j, k = PAIRS[index]
                q = r["q"].mean(axis=0) if mode.endswith("3") else r["q"][0]
                model = active[r["task"], r["stream"]]
                model.rank_pair(record(r, j, k), float(q[j] - q[k]), CFG)
            assert sum(len(net.updates) for net in active.values()) == torch.count_nonzero(mask)
            delta = []
            with torch.no_grad():
                for r in test:
                    model = active[r["task"], r["stream"]]
                    z = model(csr_matrix(r["matrix"])).numpy()
                    delta.append((z - r["logits"])[r["heads"]])
            changes.append(delta)
        yield mode, np.array(changes)
    assert not any(n.updates for n in nets.values())

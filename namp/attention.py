"""对非零格点做集合自注意力，空间坐标作为输入，不使用时间或行序号。"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class ProbabilityTensor:
    """COO 快照。索引为窗口内的 d 维坐标，未存储的位置值为零。"""

    shape: tuple[int, ...]
    entries: tuple[tuple[tuple[int, ...], float], ...]

    @property
    def center(self):
        return tuple(size // 2 for size in self.shape)

    def __getitem__(self, index):
        index = tuple(index)
        if len(index) != len(self.shape) or any(
            x < 0 or x >= n for x, n in zip(index, self.shape)
        ):
            raise IndexError(index)
        return next((v for key, v in self.entries if key == index), 0.0)

    @classmethod
    def from_chain(cls, graph, chain, k):
        if type(k) is not int or k < 1 or k % 2 == 0:
            raise ValueError("c_window must be a positive odd integer")
        # 首达质量已经在扩散阶段按层聚合。仅做坐标平移和截窗，不再归一化。
        # 把当前根点移到窗口中心。例如 k=9，三维根点的窗口下标就是 (4, 4, 4)。
        origin = graph.points[chain["root"]]
        radius = k // 2
        entries = []
        for i, probability in chain["arrivals"].items():
            if probability <= 0:
                continue
            index = tuple(int(x) - int(r) + radius for x, r in zip(graph.points[i], origin))
            if all(0 <= j < k for j in index):
                entries.append((index, float(probability)))
        # 同一批非零项按坐标排序，固定快照的表示顺序，便于查找已有的 PUCT 记录。
        return cls((k,) * len(origin), tuple(sorted(entries)))


def output_heads(directions, available):
    """单轴、全部可扩轴、除首轴外的可扩轴，分别保留一级与二级输出槽。"""
    d = len(available)
    full = int(np.count_nonzero(available))
    indices = []
    for direction in directions:
        axes = np.flatnonzero(direction)
        if len(axes) == 1:
            slot = int(axes[0])
        else:
            # 每组 d+2 个槽位，依次表示各单轴、全部可扩轴和去掉首个可扩轴的组合。
            slot = d if len(axes) == full else d + 1
        # 另一组槽位表示增量达到 2 的方向。这里的槽位与多头注意力中的 head 含义不同。
        if direction.max() > 1:
            slot += d + 2
        indices.append(slot)
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate C output slot")
    return np.asarray(indices, dtype=int)


@dataclass(frozen=True)
class SparseChain(ProbabilityTensor):
    """entries 保留原窗口的可哈希快照。网络只读 CSR 的相对格点坐标和首达质量。"""

    matrix: csr_matrix = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        d = len(self.shape)
        # 若有 m 个非零格点、状态维数为 d，网络的输入矩阵形状就是 (m, d+1)。
        # 每行依次放 d 个相对坐标与首达概率。根点这一行等价于 [0, …, 0, 1]。
        start = [0]
        columns = []
        values = []
        center = self.center
        for index, probability in self.entries:
            for j, x in enumerate(index):
                if x != center[j]:
                    columns.append(j)
                    values.append(x - center[j])
            columns.append(d)
            values.append(probability)
            start.append(len(values))
        # CSR 只记录非零元素。start 标出每行的起止位置，columns 和 values 分别存列号和值。
        matrix = csr_matrix(
            (values, columns, start), shape=(len(self.entries), d + 1), dtype=float
        )
        for array in (matrix.data, matrix.indices, matrix.indptr):
            array.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)


def _softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def _norm(x):
    centered = x - x.mean(axis=1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=1, keepdims=True) + 1e-5)
    return centered * inv, inv


def _norm_backward(delta, normalized, inv):
    return inv * (
        delta
        - delta.mean(axis=1, keepdims=True)
        - normalized * (delta * normalized).mean(axis=1, keepdims=True)
    )


def _heads(x, count):
    return x.reshape(len(x), count, -1).transpose(1, 0, 2)


def _merge(x):
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


class AttentionPriorC:
    """单层 Transformer 编码器。共享投影 → 多头注意力 → 前馈层 → 集合平均。"""

    width = 24
    heads = 4

    def __init__(self, d, k, seed):
        self.dim = d
        self.radius = max(1, k // 2)
        rng = np.random.default_rng(seed)
        h = self.width

        def weight(a, b):
            return rng.normal(0, np.sqrt(2 / (a + b)), (a, b))

        self.params = dict(
            embed=weight(d + 1, h),
            offset=np.zeros(h),
            qkv=weight(h, 3 * h),
            mix=weight(h, h),
            ff1=weight(h, 2 * h),
            b1=np.zeros(2 * h),
            ff2=weight(2 * h, h),
            b2=np.zeros(h),
            out=rng.normal(0, 0.05, (h, 2 * (d + 2))),
            bias=np.zeros(2 * (d + 2)),
        )
        self.updates = []

    def _encode(self, x):
        if not isinstance(x, csr_matrix) or x.shape[1] != self.dim + 1 or x.shape[0] < 1:
            raise ValueError(
                "expected nonempty CSR rows [relative lattice offsets, probability]"
            )
        p = self.params
        # 按半窗缩放空间坐标，保留原始概率。只有非零格点产生注意力行。
        scaled = p["embed"].copy()
        scaled[:-1] /= self.radius
        z = x @ scaled + p["offset"]
        # 每个点投影到 24 维，再拆成 4 个注意力头。q、k、v 的形状均为 (4, m, 6)。
        # 这里的 q 是注意力查询向量，动作价值 Q 另由 graph.py 计算。
        q, k, v = (_heads(t, self.heads) for t in np.split(z @ p["qkv"], 3, axis=1))
        # 每个头得到 m×m 矩阵。a[r, i, j] 表示第 r 个头更新点 i 时给点 j 的权重。
        a = _softmax((q @ k.swapaxes(1, 2)) / np.sqrt(q.shape[-1]))
        mixed = _merge(a @ v)
        y, inv1 = _norm(z + mixed @ p["mix"])
        f = np.tanh(y @ p["ff1"] + p["b1"])
        h, inv2 = _norm(y + f @ p["ff2"] + p["b2"])
        # 对所有非零格点取平均得到整条链的表示。输入保留空间位置，无需额外的时间序号。
        return h.mean(axis=0), (z, q, k, v, a, mixed, y, inv1, f, h, inv2)

    def _readout(self, h, heads):
        p = self.params
        logits = h @ p["out"] + p["bias"]
        # 只在当前可选的方向槽位上做 softmax，输出顺序与 search.candidates 的候选一一对应。
        return _softmax(logits if heads is None else logits[heads])

    def forward(self, x, *, heads=None):
        h, _ = self._encode(x)
        return h, self._readout(h, heads)

    def gradients(self, x, target, heads=None):
        """对交叉熵逐层求导，包括 Q、K、V、残差、归一化和输入投影。"""
        p = self.params
        pooled, cache = self._encode(x)
        z, q, k, v, a, mixed, y, inv1, f, h, inv2 = cache
        if heads is None:
            heads = np.arange(len(p["bias"]))
        prob = self._readout(pooled, heads)
        e = np.zeros_like(p["bias"])
        # 交叉熵对入选输出槽的梯度为预测概率减目标分布。其他槽位本轮梯度为零。
        e[heads] = prob - target
        g = dict(out=np.outer(pooled, e), bias=e)
        # 前向取了 m 个点的平均，反传时每个点均分这部分梯度。
        dh = np.broadcast_to(p["out"] @ e / len(h), h.shape)
        dy = _norm_backward(dh, h, inv2)
        g["ff2"] = f.T @ dy
        g["b2"] = dy.sum(axis=0)
        df = (dy @ p["ff2"].T) * (1 - f * f)
        g["ff1"] = y.T @ df
        g["b1"] = df.sum(axis=0)
        dz = _norm_backward(dy + df @ p["ff1"].T, y, inv1)
        g["mix"] = mixed.T @ dz
        dm = _heads(dz @ p["mix"].T, self.heads)
        dv = a.swapaxes(1, 2) @ dm
        da = dm @ v.swapaxes(1, 2)
        # 沿注意力权重反传，先求 softmax 对输入分数的梯度，再拆回查询和键两条路径。
        ds = a * (da - (da * a).sum(axis=-1, keepdims=True)) / np.sqrt(q.shape[-1])
        dq = ds @ k
        dk = ds.swapaxes(1, 2) @ q
        combined = np.concatenate([_merge(dq), _merge(dk), _merge(dv)], axis=1)
        g["qkv"] = z.T @ combined
        dz += combined @ p["qkv"].T
        g["embed"] = x.T @ dz
        g["embed"][:-1] /= self.radius
        g["offset"] = dz.sum(axis=0)
        return float(-target @ np.log(prob + 1e-30)), g

    def train(self, x, target, weight=1.0, kind="search", *, heads=None):
        loss, g = self.gradients(x, target, heads)
        norm = abs(weight) * np.sqrt(sum(float((v * v).sum()) for v in g.values()))
        # 保留真实回报的正负号。负回报使更新方向反转，分母限制过大的加权梯度。
        step = 0.005 * weight / max(1.0, norm / 5.0)
        for name, gradient in g.items():
            self.params[name] -= step * gradient
        self.updates.append(dict(kind=kind, weight=float(weight), loss=loss))

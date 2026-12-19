"""对非零格点做集合自注意力，空间坐标作为输入，不使用时间或行序号。"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F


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
        # 若有 m 个非零格点、状态维数为 d，网络的输入矩阵形状就是 (m, d+1)。
        # 每行依次放 d 个相对坐标与首达概率。根点这一行等价于 [0, …, 0, 1]。
        # 只处理已到达的 m 个格点，不创建边长为 k 的 d 维稠密窗口。
        if not self.entries:
            raise ValueError("a chain must include its root")
        points, mass = zip(*self.entries)
        offsets = np.asarray(points) - self.center
        matrix = csr_matrix(np.column_stack((offsets, mass)), dtype=float)
        for array in (matrix.data, matrix.indices, matrix.indptr):
            array.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)


class AttentionPriorC(nn.Module):
    """对非零格点做集合注意力。forward 输出候选方向的 logits，prior 返回先验概率。"""

    width = 24
    heads = 4
    learning_rate = 0.005

    def __init__(self, d, k, seed):
        super().__init__()
        self.dim = d
        self.radius = max(1, k // 2)
        h = self.width
        # 隔离模块构造时的随机初始化，避免影响调用方的 PyTorch 随机序列。
        with torch.random.fork_rng(devices=[]):
            self.embed = nn.Linear(d + 1, h)
            self.attention = nn.MultiheadAttention(h, self.heads, bias=False, dropout=0.0)
            self.norm1 = nn.LayerNorm(h, elementwise_affine=False)
            self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.Tanh(), nn.Linear(2 * h, h))
            self.norm2 = nn.LayerNorm(h, elementwise_affine=False)
            self.out = nn.Linear(h, 2 * (d + 2))
        self.double()
        self._initialize(seed)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate)
        self.updates = []

    def _checkpoint_tensors(self):
        """旧存档矩阵按输入×输出排列。state_dict 的张量共享参数内存且不参与反传。"""
        p = self.state_dict()
        return dict(
            embed=p["embed.weight"].T,
            offset=p["embed.bias"],
            qkv=p["attention.in_proj_weight"].T,
            mix=p["attention.out_proj.weight"].T,
            ff1=p["ff.0.weight"].T,
            b1=p["ff.0.bias"],
            ff2=p["ff.2.weight"].T,
            b2=p["ff.2.bias"],
            out=p["out.weight"].T,
            bias=p["out.bias"],
        )

    def checkpoint_weights(self):
        return {name: t.cpu().numpy().copy() for name, t in self._checkpoint_tensors().items()}

    def restore_weights(self, weights):
        tensors = self._checkpoint_tensors()
        if tensors.keys() != weights.keys():
            raise ValueError("incompatible C parameters")
        for name, dest in tensors.items():
            value = torch.as_tensor(weights[name], dtype=dest.dtype)
            if value.shape != dest.shape or not torch.isfinite(value).all():
                raise ValueError(f"invalid C parameter {name}")
            dest.copy_(value)

    def _initialize(self, seed):
        # 保留新任务原有的随机种子与抽样顺序。续训时 training_session 会载入全部旧权重。
        rng = np.random.default_rng(seed)
        for name, tensor in self._checkpoint_tensors().items():
            if tensor.ndim == 1:
                tensor.zero_()
            else:
                std = 0.05 if name == "out" else np.sqrt(2 / sum(tensor.shape))
                tensor.copy_(torch.from_numpy(rng.normal(0, std, tensor.shape)))

    def _features(self, matrix):
        if (
            not isinstance(matrix, csr_matrix)
            or matrix.shape[1] != self.dim + 1
            or not matrix.shape[0]
        ):
            raise ValueError(
                "expected nonempty CSR rows [relative lattice offsets, probability]"
            )
        # 只缩放相对坐标，最后一列首达概率保持原值。投影之前仍是稀疏张量。
        coo = matrix.tocoo()
        values = coo.data.astype(np.float64, copy=True)
        values[coo.col < self.dim] /= self.radius
        return torch.sparse_coo_tensor(np.stack((coo.row, coo.col)), values, coo.shape)

    def forward(self, matrix, *, heads=None):
        # m 行非零格点经投影得到 (m, 24)。四个注意力头分别计算点与点的关系。
        z = self.embed(self._features(matrix))
        context, _ = self.attention(z, z, z, need_weights=False)
        y = self.norm1(z + context)
        encoded = self.norm2(y + self.ff(y))
        # 沿格点取均值，消除行序的影响。heads 是候选方向对应的输出槽位。
        logits = self.out(encoded.mean(dim=0))
        return logits if heads is None else logits[heads]

    @torch.no_grad()
    def prior(self, matrix, *, heads=None):
        """搜索时只对当前候选做 softmax，返回 PUCT 使用的一维 NumPy 数组。"""
        return self(matrix, heads=heads).softmax(dim=0).numpy()

    def update(self, matrix, target, weight, kind, *, heads=None):
        """窗口结算时训练一次。target 可以是一个方向，也可以是融合或访问分布。"""
        self.optimizer.zero_grad(set_to_none=True)
        logits = self(matrix, heads=heads)
        loss = F.cross_entropy(logits, torch.as_tensor(target, dtype=logits.dtype))
        # 保留回报符号，负反馈会降低所选方向的概率。先加权再裁剪全网梯度。
        (weight * loss).backward()
        # 无动量 SGD 可等价地缩小步长，保留原公式，避免通用裁剪函数在分母引入额外常数。
        grads = [p.grad for p in self.parameters()]
        norm = nn.utils.get_total_norm(grads, error_if_nonfinite=True).item()
        self.optimizer.param_groups[0]["lr"] = self.learning_rate / max(1.0, norm / 5.0)
        self.optimizer.step()
        self.updates.append(dict(kind=kind, weight=float(weight), loss=loss.item()))

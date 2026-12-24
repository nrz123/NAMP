"""对非零格点做集合自注意力，空间坐标作为输入，不使用时间或行序号。"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack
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
    # 第 i 行是第 i 个候选。槽位布局由旧存档决定，不能随本次可用方向数量改变。
    d = len(available)
    steps = np.asarray(directions)
    count = np.count_nonzero(steps, axis=1)
    # 单轴取该轴编号。多轴的两种组合共用最后两个槽位 d 和 d+1。
    combined = np.where(count == np.count_nonzero(available), d, d + 1)
    slots = np.where(count == 1, steps.argmax(axis=1), combined)
    # 第二组 d+2 个槽位用于至少有一个分量增大两级的方向。
    slots += (steps.max(axis=1) > 1) * (d + 2)
    if np.unique(slots).size != slots.size:
        raise ValueError("duplicate C output slot")
    return torch.as_tensor(slots, dtype=torch.long)


@dataclass(frozen=True)
class SparseChain(ProbabilityTensor):
    """entries 保留原窗口的可哈希快照。网络只读 CSR 的相对格点坐标和首达质量。"""

    # 只有新版树键含状态分箱，旧键的空元组保持原有相等关系。
    context: tuple = ()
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


def adaptive_input(graph, chain, cfg, task, *, local=None):
    """扩大观察半径以保留所有首达点。坐标始终相对根点，不分配稠密张量。"""
    origin = graph.points[chain["root"]]
    radius = max(1, cfg.c_window // 2)
    extent = max(
        (
            max(abs(int(a) - int(b)) for a, b in zip(graph.points[i], origin))
            for i, mass in chain["arrivals"].items()
            if mass > 0
        ),
        default=0,
    )
    width = 2 * max(radius, extent) + 1
    reuse = local is not None and width == cfg.c_window
    full = local if reuse else SparseChain.from_chain(graph, chain, width)
    data = full.matrix if reuse else full.matrix.copy()
    # 只压缩窗口外的非零坐标，近点及概率列完全不变。
    far = (data.indices < len(origin)) & (np.abs(data.data) > radius)
    if not reuse:
        offsets = data.data[far]
        data.data[far] = np.sign(offsets) * radius * (1 + np.log(np.abs(offsets) / radius))
    # 附加行的末列是负的类型标记，不会写入链的概率表。保留旧网络的输入维数。
    rows = [np.r_[radius * graph.exp / cfg.max_exp, -1.0]]
    context = (1,)  # 分开存放旧窗口回报和新对照收益
    if task is not None:
        task = np.tanh(np.asarray(task, dtype=float))
        if task.shape != graph.exp.shape or not np.isfinite(task).all():
            raise ValueError("invalid search context")
        rows.append(np.r_[radius * task, -2.0])
        context += tuple(np.rint(2 * task).astype(int))
    return full, vstack([data, csr_matrix(rows)], format="csr"), context


class AttentionPriorC(nn.Module):
    """对非零格点做集合注意力。forward 输出候选方向的 logits，prior 返回先验概率。"""

    extra_inputs = 0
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
            self.embed = nn.Linear(d + 1 + self.extra_inputs, h)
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
            or matrix.shape[1] != self.embed.in_features
            or not matrix.shape[0]
        ):
            raise ValueError("expected nonempty CSR with the configured C input width")
        # 只缩放相对坐标，首达概率和可选的价值通道保持原值。投影之前仍是稀疏张量。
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
        """按候选顺序返回长度为 K 的概率张量，直接交给 PUCT，无需保留计算图。"""
        return self(matrix, heads=heads).softmax(dim=0)

    def update(self, matrix, target, weight, kind, *, heads=None):
        """窗口结算时训练一次。target 可以是一个方向，也可以是融合或访问分布。"""
        self.optimizer.zero_grad(set_to_none=True)
        logits = self(matrix, heads=heads)
        loss = F.cross_entropy(logits, torch.as_tensor(target, dtype=logits.dtype))
        # 保留回报符号，负反馈会降低所选方向的概率。先加权再裁剪全网梯度。
        self._step(loss, weight, kind)

    def compare(self, matrix, heads, difference, advantage):
        """只比较本次实际试过的两个方向。融合方向使用相同权重组合 logits。"""
        self.optimizer.zero_grad(set_to_none=True)
        margin = self(matrix, heads=heads) @ difference
        loss = F.softplus(-margin if advantage > 0 else margin)
        self._step(loss, abs(advantage), "paired_advantage")

    def rank_pair(self, credit, gap, cfg, *, reliability=1.0):
        """回合结束后，拉开赢家与输家的加权 logit。忽略近似平局，限制极端样本。"""
        if not 0 <= reliability <= 1:
            raise ValueError("expected reliability in [0,1]")
        if reliability == 0 or abs(gap) <= cfg.rank_min:
            return
        self.optimizer.zero_grad(set_to_none=True)
        logits = self(credit.matrix, heads=credit.heads)
        diff = credit.target - credit.alternative().target
        signed = logits @ (diff if gap > 0 else -diff)
        weight = abs(gap) / (cfg.rank_scale + abs(gap))
        weight *= reliability
        if len(credit.features.entries) == 1:
            weight *= 0.25
        self._step(F.softplus(cfg.rank_margin - signed), weight, "trajectory_rank")

    def _step(self, loss, weight, kind):
        (weight * loss).backward()
        # 无动量 SGD 可等价地缩小步长，保留原公式，避免通用裁剪函数在分母引入额外常数。
        grads = [p.grad for p in self.parameters()]
        norm = nn.utils.get_total_norm(grads, error_if_nonfinite=True).item()
        self.optimizer.param_groups[0]["lr"] = self.learning_rate / max(1.0, norm / 5.0)
        self.optimizer.step()
        self.updates.append(dict(kind=kind, weight=float(weight), loss=loss.item()))

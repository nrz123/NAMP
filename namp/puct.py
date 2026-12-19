"""一个搜索节点的方向统计。这里只读先验、排序和记账，不调用环境或训练网络。"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(slots=True)
class PUCT:
    """同一候选下标 i 始终对应同一方向。每个节点独立保存两条长度为 K 的向量。"""

    visits: Tensor  # N[i] 累计访问量。方向融合可以把一次访问拆成小数。
    returns: Tensor  # W[i] 累计回报，允许为负。
    restored: bool = False  # 仅用于统计旧节点首次命中，不参与评分。

    @classmethod
    def empty(cls, size: int):
        # 独立分配两条向量，避免更新 N 时同时改写 W。精度与 C 网络和旧存档一致。
        n = torch.zeros(size, dtype=torch.float64)
        return cls(n, torch.zeros_like(n))

    def rank(self, prior: Tensor, budget: int, exploration: float = 0.0):
        """一次排序。评测只用成对收益均值，同分按先验；训练加探索奖励。"""
        n = self.visits
        value = self.returns / n.masked_fill(n == 0, 1.0)
        scores = value + exploration * prior * torch.sqrt(1 + n.sum()) / (1 + n)
        order = prior.argsort(descending=True, stable=True)
        ranked = order[scores[order].argsort(descending=True, stable=True)]
        return scores, ranked[:budget]

    def legacy_rank(self, prior: Tensor, budget: int) -> tuple[Tensor, Tensor]:
        """仅在旧版复现时启用两次排序。"""
        n, w = self.visits, self.returns
        # 第一次排序决定入围资格。零访问的均值为 0，正的小数访问量仍按原值相除。
        # 例如某方向分到 0.2 次访问、累计回报 0.1，平均回报就是 0.5。
        mean = w / n.masked_fill(n == 0, 1.0)
        exploration = 1.4 * prior * torch.sqrt(1 + n.sum()) / (1 + n)
        priority = mean + exploration
        shortlist = priority.argsort(descending=True, stable=True)[:budget]

        # 第二次排序决定谁优先参与融合。用相对先验作为一份初始证据，去掉探索奖励。
        # 两次都稳定排序。最终分数相同就沿用入围顺序，入围分也相同才看候选原顺序。
        scores = (w + prior / prior.max()) / (n + 1)
        order = scores[shortlist].argsort(descending=True, stable=True)
        return scores, shortlist[order]

    def update(self, target: Tensor, reward: float) -> None:
        """窗口结束才记账。一次方向选择贡献总量为 1 的访问和总量为 reward 的回报。"""
        # 例如 target=[0.7, 0.3]、reward=−0.5，W 的增量为 [−0.35, −0.15]。
        # 零回报仍然增加访问量，下一次搜索时探索奖励会相应降低。
        self.visits += target
        self.returns += reward * target

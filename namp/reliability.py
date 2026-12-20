"""只改变轨迹反馈的抽样和权重。常规规划与实际执行使用原有路径。"""

from math import fsum

import numpy as np


def schedule(cfg, case, branch, count):
    """每三个时段各分一个名额给第一轮、第二轮和其他位置，随机打乱时段。"""
    rng = np.random.default_rng([cfg.seed, case, branch, 161])
    order = []
    while len(order) < count:
        order.extend(rng.permutation([1, 2, 0]).tolist())
    for slot in order[:count]:
        # 独立于规划器的采样随机流，不因当前决策实际可选方向数改变下一组种子。
        seeds = rng.integers(0, 2**63 - 1, size=cfg.comparisons - 1).tolist()
        yield slot, seeds, int(rng.integers(0, 2**63 - 1))


def choose(decision, slot, draw):
    """从实际展开的路径定位首次粗化，短链或无备选的情况退回可比较的位置。"""
    pool = []
    index = 0
    for i, record in enumerate(decision.passes, 1):
        for j in range(1, record["priors"] + 1):
            credit = decision.credits[index]
            if credit.reference is not None:
                group = i if i <= 2 and j == 1 else 0
                pool.append((index, credit, i, j, group))
            index += 1
    if index != len(decision.credits):
        raise ValueError("misaligned expansion path")
    if not pool:
        return None
    options = [x for x in pool if x[-1] == slot] or pool
    return options[draw % len(options)][:4]


def combine(gaps):
    """平均差决定赢家。均值平方与二阶矩之比抑制符号冲突和偶发的大差值。"""
    avg = fsum(gaps) / len(gaps)
    second = fsum(x * x for x in gaps) / len(gaps)
    return avg, min(1.0, avg * avg / second) if second else 0.0

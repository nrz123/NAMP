"""自适应格长、动作分辨率与可选动力学模型 B。"""

from collections import Counter, defaultdict

import numpy as np


def tv(p, q):
    # 总变差距离统计两条离散规律的差异。缺失分支按零概率处理，相同分布距离为 0。
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in p.keys() | q.keys())


def distribution(items):
    if not items:
        return {}
    return {k: v / len(items) for k, v in Counter(items).items()}


def _width_score(current, following, action_bins, cut, scale, width):
    """单维候选格长的留出损失、量化误差和复杂度。按时间顺序划分。"""
    origin = current.min()
    cells = np.floor((current - origin) / width + 0.5).astype(int)
    # 对起点和终点分别取最近格点后相减，得到动作跨过的格数。
    steps = np.floor((following - origin) / width + 0.5).astype(int) - cells
    counts = defaultdict(Counter)
    for i in range(cut):
        counts[cells[i], action_bins[i]][steps[i]] += 1
    fallback = Counter(steps[:cut])
    support = len(fallback) + 1
    loss = 0.0
    for i in range(cut, len(current)):
        # 后段样本用于检验预测效果。没见过的格点动作组合回退到全局位移频数。
        observed = counts.get((cells[i], action_bins[i]), fallback)
        probability = (observed[steps[i]] + 0.5) / (sum(observed.values()) + 0.5 * support)
        loss -= np.log(probability)
    motion = following[cut:] - current[cut:]
    error = np.mean(np.abs(motion - width * steps[cut:])) / scale
    complexity = len(set(cells[:cut])) / cut
    # 分数越小越好。格子太粗会丢失位移细节，太细又会让有效样本分散。
    score = loss / (len(current) - cut) + 0.4 * error + 0.15 * complexity
    return float(score), float(width), float(error), float(complexity)


def adaptive_precision(states, actions, following, floor=1e-3):
    """逐维选择格长。代价相同时选较细的格长，并保留选择依据。"""
    states = np.asarray(states)
    following = np.asarray(following)
    count, dimensions = states.shape
    if count < 4:
        raise ValueError("precision fitting needs at least four transitions")
    cut = max(2, int(0.7 * count))
    # 动作离散化只用于初始格长评分，所有维度和候选格长共用同一组分箱。
    action_bins = list(map(tuple, np.floor((np.asarray(actions) + 1) * 2).astype(int)))
    widths = np.zeros(dimensions)
    detail = []
    for axis in range(dimensions):
        current = states[:, axis]
        target = following[:, axis]
        movement = np.abs(target - current)
        nonzero = movement[movement > floor]
        typical = float(np.median(nonzero)) if len(nonzero) else floor
        scale = max(typical, float(np.ptp(current)) / 16, floor)
        # 以典型移动量和状态跨度估计参考值，再比较它的 1/4、1/2、1、2、4 倍。
        candidates = np.unique(np.maximum(floor, scale * 2.0 ** np.arange(-2, 3)))
        score, width, error, complexity = min(
            _width_score(current, target, action_bins, cut, scale, w) for w in candidates
        )
        widths[axis] = width
        detail.append(
            dict(
                axis=axis,
                width=width,
                reference=scale,
                score=score,
                error=error,
                complexity=complexity,
            )
        )
    return widths, detail


class FrozenB:
    """Deterministic neural feature-displacement regressor, trained ONCE.
    No mixture, dropout, random prototype choice or output noise.
    """

    def fit(self, s, a, y, seed=1):
        from sklearn.neural_network import MLPRegressor

        s = np.asarray(s)
        a = np.asarray(a)
        y = np.asarray(y)
        # 将每个样本的出发坐标和动作横向拼接为输入，监督目标是位移 y − s。
        X = np.c_[s, a]
        self.mean = X.mean(0)
        self.std = np.maximum(X.std(0), 1e-4)
        delta = y - s
        self.delta_mean = delta.mean(0)
        self.scale = np.maximum(delta.std(0), 1e-4)
        # 所有样本的位移近乎相同时，直接保存均值即可预测。
        if np.all(np.ptp(delta, axis=0) < 1e-10):
            self.model = None
        else:
            self.model = MLPRegressor(
                hidden_layer_sizes=(32,),
                activation="tanh",
                solver="lbfgs",
                max_iter=500,
                random_state=seed,
                alpha=0.001,
            ).fit((X - self.mean) / self.std, (delta - self.delta_mean) / self.scale)
        self.train_count = len(X)
        self.fit_calls = 1
        self.domain_min = X.min(0)
        self.domain_max = X.max(0)
        return self

    def predict(self, s, a):
        s = np.asarray(s, float)
        x = np.r_[s, a]
        delta = (
            self.delta_mean
            if self.model is None
            else self.delta_mean
            + np.asarray(self.model.predict(((x - self.mean) / self.std)[None, :])).reshape(-1)
            * self.scale
        )
        return s + delta


def action_widths(h, outcomes):
    widths = np.asarray(h, float).copy()
    for i, col in enumerate(np.asarray(outcomes, float).T):
        # 同一初态下比较不同代表动作的后继。用非零间距的中位数限制格长，减少动作混叠。
        gap = np.diff(np.sort(col))
        gap = gap[gap > 1e-10 * max(np.max(abs(col)), 1)]
        if gap.size:
            widths[i] = min(widths[i], float(f"{np.median(gap):.12g}"))
    return widths

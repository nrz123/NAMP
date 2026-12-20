"""独立配对赛道下，双侧精确 McNemar 检验的前瞻功效。仅用于设计下一轮。"""

import numpy as np
from scipy.stats import binom


def power(n, win, loss, alpha=0.05 / 3):
    """两种不一致结果的无条件概率分别是 win、loss。其余为同胜或同败。"""
    if not (n > 0 and min(win, loss) >= 0 and 0 < win + loss <= 1 and 0 < alpha < 1):
        raise ValueError("invalid design")
    m = np.arange(n + 1)
    # 在所有可能的不一致对数 m 下，求 H0 能拒绝的最大左尾计数 k。
    k = binom.ppf(alpha / 2, m, 0.5).astype(int)
    k -= binom.cdf(k, m, 0.5) > alpha / 2
    q = win / (win + loss)
    reject = binom.cdf(k, m, q) + binom.sf(m - k - 1, m, q)
    return float(binom.pmf(m, n, win + loss) @ reject)


if __name__ == "__main__":
    for n in (24, 96, 216, 480):
        for win, loss in ((0.25, 0.10), (0.30, 0.15), (0.25, 0.15)):
            print(n, win, loss, round(power(n, win, loss), 4))

"""离线检查。固定相位序列后，两个物理分量均为初态和连续动作序列的仿射函数。"""

import numpy as np
from scipy.optimize import linprog


def certificate(env, state, steps):
    """返回最大公共余量与可行控制，余量按各约束域宽度归一化。"""
    low, high = np.asarray(env.bounds, float).T
    # free 是零控制下的状态，gain 的第 j 列是第 j 个动作的线性影响。
    free = np.asarray(state[:2], float)
    gain = np.zeros((2, steps))
    rows, rhs = [], []
    for i in range(steps):
        t = (int(state[2]) + i) % env.period
        offset = np.array(env.advance(0.0, 0.0, t, 0.0))
        a = (
            np.array([env.advance(1.0, 0.0, t, 0.0), env.advance(0.0, 1.0, t, 0.0)]).T
            - offset[:, None]
        )
        free = a @ free + offset
        gain = a @ gain
        gain[:, i] = np.array(env.advance(0.0, 0.0, t, 1.0)) - offset
        rows.extend([np.column_stack((gain, high - low)), np.column_stack((-gain, high - low))])
        rhs.extend([high - free, free - low])
    result = linprog(
        [0] * steps + [-1],
        A_ub=np.vstack(rows),
        b_ub=np.concatenate(rhs),
        bounds=[(-1, 1)] * steps + [(None, None)],
        method="highs",
    )
    assert result.success, result.message
    return float(result.x[-1]), result.x[:-1]


def feasible(env, state, n):
    return not env.event(state) and (n == 0 or certificate(env, state, n)[0] >= -1e-8)


def first_loss(env, path):
    """仅对可行初态的失败路径使用。不可行前缀继续延长也无法恢复，故可二分。"""
    states = [env.s] + [step["state"] for step in path]
    a, b = 0, len(path)
    assert env.event(states[b])
    while b - a > 1:
        k = (a + b) // 2
        if feasible(env, states[k], env.limit - k):
            a = k
        else:
            b = k
    assert feasible(env, states[a], env.limit - a)
    assert not feasible(env, states[b], env.limit - b)
    # 从第 b 个动作开始计，最短几步后一定越界。包含该动作本身。
    if env.event(states[b]):
        return b, 1
    lo = 0
    # 实际失败时，其他动作仍可能延长存活，必须允许检查到完整期限。
    hi = env.limit - b
    while hi - lo > 1:
        k = (lo + hi) // 2
        if feasible(env, states[b], k):
            lo = k
        else:
            hi = k
    return b, hi + 1

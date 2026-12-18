"""仅供离线核查，规划器无法读取未来可行集合。"""
import math

from scenarios.tanks import Dual


def feasible(env, state, remaining):
    """区间传播判定是否存在保持开区间安全约束的连续控制序列。"""
    if env.event(state):
        return False
    lo = hi = state[0]
    phase = state[-1]
    if isinstance(env, Dual):
        total = state[0] + state[1]
        for k in range(remaining):
            a, b = env.demand(phase + k)
            total += 1.2 - a - b
            lo = max(lo - a, 0, total - env.capacity)
            hi = min(hi + 1.2 - a, env.capacity, total)
            if hi - lo <= 1e-10:
                return False
    else:
        for _ in range(remaining):
            demand = 1 + math.sin(math.pi * phase / 4)
            lo = max(0, lo - demand)
            hi = min(3.4, hi + 1.2 - demand)
            if hi - lo <= 1e-10:
                return False
            phase = (phase + 1) % 8
    return True


def safety_margin(env):
    """独立线性规划，最大化未来所有液位到上下界的最小距离。"""
    from scipy.optimize import linprog

    n = env.limit
    cap = env.capacity if isinstance(env, Dual) else 3.4
    state = env.s
    constraints, limits = [], []
    for k in range(1, n + 1):
        state = env.transition(state, [0])
        for axis, value in enumerate(state[:-1]):
            coef = [0.6 * (-1)**axis] * k + [0] * (n - k)
            constraints.extend([coef + [1], [-x for x in coef] + [1]])
            limits.extend([cap - value, value])
    result = linprog(
        [0] * n + [-1], constraints, limits,
        bounds=[(-1, 1)] * n + [(None, None)], method="highs"
    )
    if not result.success:
        raise ValueError(result.message)
    return -result.fun


def representative_path(env):
    """在这两个任务中，固定初态和步数后第一罐液位确定整个状态。"""
    states = [env.s]
    for _ in range(env.limit):
        reached = {}
        for state in states:
            for a in env.actions:
                nxt = env.transition(state, a)
                if not env.event(nxt):
                    reached[round(nxt[0], 9)] = nxt
        states = list(reached.values())
    return bool(states)

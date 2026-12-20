"""六步局部参考。仅供外部评估，NAMP 不接收此处的可达性或动作值。"""

import numpy as np

DT = 0.35
DAMP = 1 + DT * 0.17
IMPULSE = 2 * DT


def batch(env, states, actions):
    """单步批量重算 MuJoCo 的隐式阻尼欧拉积分和线段碰撞。每行计一次调用。"""
    states = np.asarray(states, dtype=float)
    q = states[:, :2]
    vel = (states[:, 2:] + IMPULSE * np.asarray(actions)) / DAMP
    end = q + DT * vel
    step = end - q
    norm = (step * step).sum(1)
    contact = np.zeros(len(end), dtype=bool)
    for x, y, r in env.obstacles:
        d = (np.array([x, y]) - q) * step
        t = np.divide(d.sum(1), norm, out=np.zeros_like(norm), where=norm > 0)
        nearest = q + t.clip(0, 1)[:, None] * step
        hit = (~contact) & (np.hypot(nearest[:, 0] - x, nearest[:, 1] - y) <= r)
        end[hit] = nearest[hit]
        contact |= hit
    x, y = end.T
    failure = contact | (x <= -1) | (x >= 9) | (abs(y) >= 2.2)
    stopped = (np.hypot(x - env.goal[0], y) <= env.radius) & (
        np.hypot(*vel.T) <= env.stop_speed
    )
    return np.column_stack((end, vel)), np.where(failure, -1, stopped.astype(int))


def expand(env, states):
    """按源点再按动作排列，确保并列分数的处理可重复。"""
    return batch(
        env, np.repeat(states, len(env.actions), axis=0), np.tile(env.actions, (len(states), 1))
    )


def may_park(env, states, remaining):
    """必要条件。忽略障碍，分别包围每一轴的可达位置及终点可制动速度。"""
    possible = np.zeros(len(states), dtype=bool)
    vmax = states[:, 2:]
    vmin = vmax
    upper, lower = [], []
    for _ in range(remaining):
        vmax = (vmax + IMPULSE) / DAMP
        vmin = (vmin - IMPULSE) / DAMP
        upper.append(vmax)
        lower.append(vmin)
        # 终点速度每轴至多 stop_speed。逆推可制动的速度区间并与正向界相交。
        bound = env.stop_speed
        lo, hi = states[:, :2].copy(), states[:, :2].copy()
        ok = np.ones(len(states), dtype=bool)
        for a, b in zip(reversed(lower), reversed(upper)):
            left, right = np.maximum(a, -bound), np.minimum(b, bound)
            ok &= (left <= right + 1e-10).all(axis=1)
            lo += DT * left
            hi += DT * right
            bound = DAMP * bound + IMPULSE
        gap = np.maximum(0, np.maximum(lo - env.goal, env.goal - hi))
        possible |= ok & (np.hypot(*gap.T) <= env.radius + 1e-10)
    return possible


def survival(env, state, time, horizon):
    """已排除成功时，找到任一存活到期的路径即可返回零。否则选择最晚失败。"""
    if time == horizon:
        return 0.0, 0
    children, events = expand(env, state[None, :])
    assert not (events > 0).any()
    calls = len(children)
    best = -(env.gamma ** (time + 1))
    for child in children[events == 0]:
        value, added = survival(env, child, time + 1, horizon)
        calls += added
        best = max(best, value)
        if best == 0:
            break
    return best, calls


def solve(env, action, horizon, method="all", cap=None):
    """固定首动作。分别返回六步最优回报或束搜索估计，以及实际状态转移数。"""
    if horizon < 1 or method not in ("all", "bound", "beam"):
        raise ValueError("invalid horizon or method")
    states, event = batch(env, env.s[None, :], np.asarray(action)[None, :])
    calls = 1
    if event[0]:
        return float(env.gamma * event[0]), calls
    first = states[0]
    best = -1.0
    for t in range(2, horizon + 1):
        if method == "bound":
            states = states[may_park(env, states, horizon - t + 1)]
            if not len(states):
                # 排除停靠并不代表必然碰撞。必须回到未经筛选的首步后继检查生存。
                break
        if method == "beam":
            width = (cap - calls) // (len(env.actions) * (horizon - t + 1))
            if width < 1:
                return 0.0, calls
            if len(states) > width:
                scores = np.array([env.score(s) for s in states])
                states = states[np.argsort(-scores, kind="stable")[:width]]
        children, events = expand(env, states)
        calls += len(children)
        if (events > 0).any():
            best = max(best, env.gamma**t)
            if method != "all":
                return best, calls
        if (events < 0).any():
            best = max(best, -(env.gamma**t))
        states = children[events == 0]
        if not len(states):
            break
    if method == "bound":
        value, used = survival(env, first, 1, horizon)
        return value, calls + used
    return max(0.0, best) if len(states) else best, calls


def values(env, horizon, method="all", budget=None):
    """统一评估九个代表首动作。束搜索按首动作平分预算，不转借早停余量。"""
    cap = None if budget is None else budget // len(env.actions)
    if method == "beam" and (cap is None or cap < 1):
        raise ValueError("one prediction per first action required")
    results = [solve(env, a, horizon, method, cap) for a in env.actions]
    q, calls = zip(*results)
    if budget is not None:
        assert sum(calls) <= budget
    return np.array(q), sum(calls)


def scalar_values(env, horizon):
    """直接调用原始 MuJoCo 的递归 Bellman 枚举。独立检查批量积分与终止逻辑。"""

    def q(state, action, depth):
        nxt = env.predict(state, action)
        event = env.event(nxt)
        if event or depth == horizon:
            return event * env.gamma**depth
        return max(q(nxt, a, depth + 1) for a in env.actions)

    before = env.calls
    result = np.array([q(env.s, action, 1) for action in env.actions])
    return result, env.calls - before

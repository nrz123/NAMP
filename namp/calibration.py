"""对已知确定性模型做两步根评分校准。仅作用于执行排序，不写回格点价值。"""

import numpy as np


def physical_prefix(env, state, actions, decay, remaining):
    """每个候选试走一步，再在安全后继上枚举代表动作。终止边不计阶段奖励。"""
    values, live = [], []
    for u in actions:
        y = env.predict(state, u)
        event = env.event(y)
        r = event or env.waypoint_reward(y)
        live.append(not event and remaining > 1)
        if live[-1]:
            targets = (env.predict(y, a) for a in env.actions)
            best = max(env.event(z) or env.waypoint_reward(z) for z in targets)
            r += decay * best
            # 第二步所有代表动作都失败时，不为这条短前缀添加远期修正。
            live[-1] = best not in (-1, 1)
        values.append(decay * r)
    return np.array(values), np.array(live)


def grid_prefix(graph, n, representatives):
    """相同时域、零尾值。仅图内普通后继贡献第二步，图外历史值归入残差。"""
    i = graph.root
    v = graph.b[:, :representatives].max(axis=1)
    return graph.b[i, :n] + graph.D[i, :n] @ v


def blend(prefix, live, residual, cap):
    """只缩放候选间的差值。共用一个比例，保留残差的相对大小和顺序。"""
    result = prefix.copy()
    if live.any():
        delta = residual[live] - np.median(residual[live])
        result[live] += delta * (cap / max(cap, np.max(np.abs(delta))))
    return result


def calibrate(planner, graph, scores, width):
    """仅在场景显式提供安全奖励跨度时启用。不改变候选集合和真实环境状态。"""
    sim = planner.boundary
    if sim.b is not None or not 0 < width < 1:
        raise ValueError("calibration requires deterministic dynamics and bounded rewards")
    env, decay = sim.env, planner.layer_decay
    calls = env.calls
    actions = [row.action for row in graph.rows[graph.root]]
    prefix, live = physical_prefix(env, env.s, actions, decay, env.limit - env.steps)
    planner.metrics["calibration_calls"] += env.calls - calls
    residual = scores - grid_prefix(graph, len(actions), len(planner.actions))
    corrected = blend(prefix, live, residual, decay * width / 8)
    planner.metrics["raw_rank_changes"] += int(np.argmax(corrected) != np.argmax(scores))
    planner.metrics["tail_rank_changes"] += int(np.argmax(corrected) != np.argmax(prefix))
    return corrected

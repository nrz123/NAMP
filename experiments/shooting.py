"""R144 采样预测控制器。批量预测与 lag36 一致，真实执行走原 MuJoCo 环境。"""

from math import ceil

import numpy as np
from scipy.special import softmax

from experiments.flight_clearance import BUFFER, HALF, RADIUS, ClearanceTrial

HORIZON = 8
ROUNDS = 4
SIGMA = 0.65
TEMPERATURE = 0.10
PLANNING_SEED = 73


def predict(env, x, states, actions):
    """按列传入 y, z, 滚转角, 横速, 升降速度, 角速度。一行轨迹算一次模型调用。"""
    y, z, angle, vy, vz, rate = states.T
    normal = np.maximum(0.7, np.cos(angle))
    thrust = np.minimum(16, (9.81 + 3.5 * actions[:, 1]) / normal)
    torque = np.clip(-0.6 * (0.45 * actions[:, 0] + angle), -0.7, 0.7)
    if x == env.s[0]:
        prev_t = np.clip(env.previous[0], 0, 16)
        prev_u = np.clip(env.previous[1], -0.7, 0.7)
    else:
        prev_t = np.clip((9.81 + 0.4 * vz) / normal, 0, 16)
        prev_u = np.clip(0.12 * rate, -0.7, 0.7)
    # MuJoCo 默认欧拉积分先隐式处理关节阻尼，再用新速度更新位置。
    for j in range(5):
        t, u = (thrust, torque) if j else (prev_t, prev_u)
        vy = (vy - 0.05 * t * np.sin(angle)) / 1.02
        vz = (vz + 0.05 * (t * np.cos(angle) - 9.81)) / 1.02
        rate = (rate + 5 * u) / 1.6
        y, z, angle = y + 0.05 * vy, z + 0.05 * vz, angle + 0.05 * rate
    return np.column_stack((y, z, angle, vy, vz, rate))


def rewards(env, x, states):
    """保持原门中心、换向、门前余量和吸收边界。与标量实现逐项对照测试。"""
    y, z, angle, vy, vz, rate = states.T
    failed = (
        (np.abs(y) >= 2 - RADIUS)
        | (z <= 0.25 + RADIUS)
        | (z >= 3.75 - RADIUS)
        | (np.abs(angle) >= 1.1)
    )
    yr, zr, vyr, vzr, bank = env.curve(x)
    turn = angle - bank
    speed = ((vy - vyr - 1.2 * turn) / 0.92) ** 2 + (vz - vzr) ** 2
    pose = (turn / 0.48) ** 2 + (rate / 5) ** 2
    if x in env.planes:
        gy, gz = env.planes[x]
        dy, dz = np.abs(y - gy), np.abs(z - gz)
        distance = np.maximum(dy, dz)
        failed |= distance >= HALF - RADIUS - 1e-12
        peak = env.gate_anchor_peak * (1 - (dy / HALF) ** 2) * (1 - (dz / HALF) ** 2)
        value = (
            peak
            * np.exp(-0.5 * (pose + speed))
            * np.maximum(0, 1 - (distance / (HALF - RADIUS)) ** 2)
        )
    else:
        distance = ((y - yr) ** 2 + (z - zr) ** 2) / 0.45**2
        value = 0.16 * np.exp(-0.5 * (distance + speed + pose))
        if x + 0.5 in env.planes:
            gy, gz = env.planes[x + 0.5]
            miss = np.maximum(
                np.abs(y + 0.25 * vy - 0.5 * 9.81 * 0.25**2 * angle - gy),
                np.abs(z + 0.25 * vz - gz),
            )
            excess = np.maximum(0, miss - (HALF - RADIUS - BUFFER))
            value *= np.exp(-0.5 * (excess / 0.15) ** 2)
    goal = x >= env.finish
    return np.where(failed, -1.0, 1.0 if goal else value), failed | goal


def rollout(env, samples):
    """终止即从批中移除，计费按实际试算的单轨迹单控制步数。"""
    n, horizon, _ = samples.shape
    active = np.arange(n)
    states = np.broadcast_to(env.s[1:], (n, 6))
    result = np.zeros(n)
    calls = 0
    x = env.s[0]
    for j in range(horizon):
        calls += len(active)
        states = predict(env, x, states, samples[active, j])
        x += 0.5
        values, done = rewards(env, x, states)
        result[active] += env.gamma**j * values
        active, states = active[~done], states[~done]
        if not len(active):
            break
    return result, calls


def optimize(env, kind, n, nominal, rng):
    sigma = SIGMA
    calls = 0
    for _ in range(ROUNDS):
        noise = rng.normal(size=(n, *nominal.shape)) * sigma
        candidates = np.clip(nominal + noise, -1, 1)
        scores, count = rollout(env, candidates)
        calls += count
        if kind == "cem":
            k = ceil(n / 10)
            elite = candidates[np.argsort(-scores, kind="stable")[:k]]
            nominal = elite.mean(axis=0)
            sigma = np.maximum(elite.std(axis=0), 0.08)
        elif kind == "mppi":
            # 采样控制变体。交叉项系数为 0.1 × 温度，不平滑动作。
            cross = (nominal * noise).sum(axis=(1, 2)) / SIGMA**2
            weights = softmax(scores / TEMPERATURE - 0.1 * cross)
            nominal = np.clip(nominal + np.einsum("i,ijk->jk", weights, noise), -1, 1)
        else:
            raise ValueError(kind)
    return nominal, calls


def simulate(case, arm):
    env = ClearanceTrial(case, "lag36")
    result = env.description()
    kind = arm.rstrip("0123456789")
    n = int(arm[len(kind) :])
    rng = np.random.default_rng([PLANNING_SEED, case])
    initial = np.zeros((HORIZON, 2))
    steps = []
    while env.steps < env.limit and not env.event(env.s):
        plan, calls = optimize(env, kind, n, initial, rng)
        state = env.step(plan[0])
        steps.append(dict(action=plan[0].tolist(), state=state.tolist(), calls=calls))
        initial = np.vstack((plan[1:], np.zeros(2)))
    return dict(
        result,
        name="lag36",
        arm=arm,
        steps=steps,
        calls=sum(s["calls"] for s in steps),
        outcome=env.outcome(env.s),
        source=None,
    )

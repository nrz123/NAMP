"""多时距反馈。采样时复制环境，等实际轨迹与全部对照轨迹完成才改动学习器。"""

from math import fsum

from .feedback import fork


def contrast(actual, other, remaining, gamma, window):
    """从改选动作的时刻开始折扣。失败只计一次，终止后的回报为零。"""
    if not 0 < min(len(actual), len(other)) <= max(len(actual), len(other)) <= remaining:
        raise ValueError("invalid branch length")
    horizons = sorted(
        {h for h in (window, 2 * window, 4 * window, remaining) if h <= remaining}
    )

    def total(rewards, h):
        return fsum(gamma**k * r for k, r in enumerate(rewards[:h], 1))

    gaps = [total(actual, h) - total(other, h) for h in horizons]
    return horizons, gaps, fsum(gaps) / len(gaps)


def stage(env):
    return float(env.event(env.s) or env.waypoint_reward(env.s))


def simulate(shadow, level, chosen):
    """只改一次粗化。之后仍由完整规划器决策，绝不复用主分支后续动作。"""
    env = shadow.boundary.env
    calls = env.calls
    actions, rewards = [], []
    while env.steps < env.limit and not env.event(env.s):
        d = shadow.plan(alternative_level=level)
        if level is not None:
            if d.credits[level].direction.tolist() != chosen.alternative().direction.tolist():
                raise RuntimeError("paired direction mismatch")
            level = None
        shadow.execute(d)
        actions.append(d.action)
        rewards.append(stage(env))
    return dict(actions=actions, rewards=rewards, calls=env.calls - calls)


def select(d, index):
    """轮换迭代与尺度，不根据之后的轨迹表现筛选方向。"""
    options = [(i, c) for i, c in enumerate(d.credits) if c.reference is not None]
    return options[index % len(options)] if options else None


def collect(p):
    """整回合构成一次存档窗口。每个等长时段抽一步，采样位置随回合轮换。"""
    env, cfg = p.boundary.env, p.c
    p.branch += 1
    count = min(cfg.probes, env.limit)
    start = (p.branch - 1) % max(1, env.limit // count)
    probes = {start + i * env.limit // count: i for i in range(count)}
    pending, steps, pairs = [], [], []
    while env.steps < env.limit and not env.event(env.s):
        i = probes.get(env.steps)
        if i is not None:
            shadow = fork(p)
        d = p.plan()
        if i is not None:
            choice = select(d, p.branch - 1 + 5 * i)
            if choice:
                level, chosen = choice
                pending.append((d.step, chosen, level, shadow))
        p.execute(d)
        steps.append(
            dict(
                action=d.action,
                state=env.s.tolist(),
                reward=stage(env),
                paths=[s["path"] for s in d.passes],
            )
        )

    # fork 为节省内存只浅复制树节点并共享 C。所有对照必须先跑完，才可以更新。
    rewards = [s["reward"] for s in steps]
    for step, chosen, level, shadow in pending:
        alt = simulate(shadow, level, chosen)
        horizons, gaps, gap = contrast(
            rewards[step:], alt["rewards"], env.limit - step, env.gamma, cfg.window
        )
        pairs.append(
            dict(
                step=step,
                level=level,
                direction=chosen.direction.tolist(),
                alternative=chosen.alternative().direction.tolist(),
                alt=alt,
                horizons=horizons,
                gaps=gaps,
                gap=gap,
            )
        )

    for (_, chosen, _, _), pair in zip(pending, pairs, strict=True):
        gap = pair["gap"]
        advantage = max(-1.0, min(1.0, gap / 2)) if abs(gap) > cfg.rank_min else 0.0
        chosen.node.update(chosen.target, advantage)
        chosen.node.update(chosen.alternative().target, -advantage)
        p.C.rank_pair(chosen, gap, cfg)
        p.metrics["pairs"] += 1
        p.metrics["ties"] += int(advantage == 0)
        p.metrics["pair_calls"] += pair["alt"]["calls"]
    return dict(branch=p.branch, steps=steps, pairs=pairs, updates=p.C.updates)

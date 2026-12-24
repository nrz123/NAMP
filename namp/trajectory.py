"""多时距反馈。采样时复制环境，等实际轨迹与全部对照轨迹完成才改动学习器。"""

from math import fsum

from . import reliability
from .config import ReliableConfig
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


def retest(shadow, level, chosen, seeds, cfg):
    """两个分支都从干预前的副本出发。先采一次未来噪声，再复制给备选。"""
    results = []
    for seed in seeds:
        main = fork(shadow)
        env = main.boundary.env
        left = env.limit - env.steps
        env.resample_future(seed)
        other = fork(main)
        a = simulate(main, None, None)
        b = simulate(other, level, chosen)
        _, _, gap = contrast(a["rewards"], b["rewards"], left, env.gamma, cfg.window)
        results.append(dict(seed=seed, main=a, alt=b, gap=gap))
    return results


def collect(p):
    """整回合构成一次存档窗口。每个等长时段抽一步，采样位置随回合轮换。"""
    env, cfg = p.boundary.env, p.c
    p.branch += 1
    count = min(cfg.probes, env.limit)
    start = (p.branch - 1) % max(1, env.limit // count)
    probes = {start + i * env.limit // count: i for i in range(count)}
    plans = (
        list(reliability.schedule(cfg, env.seed, p.branch, count))
        if isinstance(cfg, ReliableConfig)
        else None
    )
    # Optional schedule: one opportunity per segment, picked before feedback.
    # Keep the historical rotated offsets for all earlier studies.
    first_available = getattr(p, "first_comparable", False)
    used = set()
    pending, steps, pairs = [], [], []
    while env.steps < env.limit and not env.event(env.s):
        i = probes.get(env.steps)
        if first_available:
            slot_index = env.steps * count // env.limit
            i = None if slot_index in used else slot_index
        if i is not None:
            shadow = fork(p)
        d = p.plan()
        if i is not None:
            info = {}
            if plans is None:
                choice = select(d, p.branch - 1 + 5 * i)
            else:
                slot, seeds, draw = plans[i]
                choice = reliability.choose(d, slot, draw)
                if choice:
                    info = dict(
                        slot=slot,
                        seeds=seeds,
                        iteration=choice[2],
                        depth=choice[3],
                        entries=len(choice[1].features.entries),
                    )
            if choice:
                used.add(i)
                level, chosen = choice[:2]
                pending.append((d.step, chosen, level, shadow, info))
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
    for step, chosen, level, shadow, info in pending:
        if info:
            repeats = retest(shadow, level, chosen, info.pop("seeds"), cfg)
            p.metrics["pair_calls"] += sum(
                x["main"]["calls"] + x["alt"]["calls"] for x in repeats
            )
        alt = simulate(shadow, level, chosen)
        horizons, gaps, gap = contrast(
            rewards[step:], alt["rewards"], env.limit - step, env.gamma, cfg.window
        )
        if info:
            avg, confidence = reliability.combine([gap, *(x["gap"] for x in repeats)])
            info.update(repeats=repeats, observed=gap, reliability=confidence)
            gap = avg
        pairs.append(
            dict(
                **info,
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

    for (_, chosen, _, _, _), pair in zip(pending, pairs, strict=True):
        gap = pair["gap"]
        advantage = max(-1.0, min(1.0, gap / 2)) if abs(gap) > cfg.rank_min else 0.0
        # 同一位置只结算一次，保留一次访问，按可靠性缩减成对回报和排序权重。
        confidence = pair.get("reliability", 1.0)
        advantage *= confidence
        chosen.node.update(chosen.target, advantage)
        chosen.node.update(chosen.alternative().target, -advantage)
        p.C.rank_pair(chosen, gap, cfg, reliability=confidence)
        # R223 optional auxiliary loss. Use actual visits, never a fabricated winner.
        if getattr(p, "success_visits", False) and env.event(env.s) == 1:
            visits = chosen.node.visits
            target = visits / visits.sum()
            pair["visit_target"] = target.tolist()
            p.C.update(chosen.matrix, target, 0.1, "success_visits", heads=chosen.heads)
        p.metrics["pairs"] += 1
        p.metrics["ties"] += int(advantage == 0)
        p.metrics["pair_calls"] += pair["alt"]["calls"]
    return dict(branch=p.branch, steps=steps, pairs=pairs, updates=p.C.updates)

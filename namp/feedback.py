"""抽样成对归因。只在确定性仿真副本上改一次方向，两个分支共用同一结算时刻。"""

from copy import copy, deepcopy


def fork(planner):
    """隔离环境、随机数、价值表与采样证据。网络及树的张量在结算前只读。"""
    # plan 会清空这些缓存。跳过图对象还能避免沿图中的引用复制整个规划器。
    memo = {
        id(getattr(planner, name)): {} for name in ("row_cache", "fit_cache", "chain_cache")
    }
    memo[id(planner.C)] = planner.C
    memo[id(planner.legacy)] = planner.legacy
    memo[id(planner.tree)] = {key: copy(node) for key, node in planner.tree.items()}
    return deepcopy(planner, memo)


def rollout(branch, until, level=None, expected=None):
    """已执行的前缀不变。只在第一步替换指定顺序的一次粗化，后续动作重新规划。"""
    env = branch.boundary.env
    calls = env.calls
    actions = []
    event = env.event(env.s)
    while not event and env.steps < until:
        decision = branch.plan(alternative_level=level)
        if level is not None and decision.credits[level].direction.tolist() != expected:
            raise RuntimeError("paired replay changed the reference direction")
        level = None
        actions.append(decision.action)
        event = branch.execute(decision)
    return float(event or env.score(env.s)), actions, env.calls - calls


def compare(planner, shadow, decision, until):
    """每个窗口只检验一对方向。未干预层、后续控制和重复节点都不重复记账。"""
    choices = [(i, c) for i, c in enumerate(decision.credits) if c.reference is not None]
    if not choices:
        return None
    level, chosen = choices[(planner.branch - 1) % len(choices)]
    other = chosen.alternative()
    env = planner.boundary.env
    actual = float(env.event(env.s) or env.score(env.s))
    extension, extra_calls = [], 0
    if not env.event(env.s) and env.steps < until:
        actual, extension, extra_calls = rollout(fork(planner), until)
    baseline, actions, calls = rollout(shadow, until, level, other.direction.tolist())

    # 两边的初始评分完全相同，比较净进展时初值相消。除以 2 将差值限制在 [-1,1]。
    advantage = (actual - baseline) / 2
    node = chosen.node
    node.update(chosen.target, advantage)
    node.update(other.target, -advantage)
    weight = 0.25 if len(chosen.features.entries) == 1 else 1.0
    if advantage:
        planner.C.compare(
            chosen.matrix, chosen.heads, chosen.target - other.target, weight * advantage
        )
    planner.metrics["pair_calls"] += calls + extra_calls
    planner.metrics["pairs"] += 1
    planner.metrics["ties"] += int(advantage == 0)
    index = level
    for iteration, record in enumerate(decision.passes, 1):
        if index < record["priors"]:
            break
        index -= record["priors"]
    extra = {"iteration": iteration} if planner.memory is not None else {}
    return dict(
        **extra,
        step=decision.step + 1,
        level=index + 1,
        until=until,
        direction=chosen.direction.tolist(),
        alternative=other.direction.tolist(),
        actual=actual,
        baseline=baseline,
        advantage=advantage,
        c_weight=weight,
        extension=extension,
        alternative_actions=actions,
        calls=calls + extra_calls,
    )

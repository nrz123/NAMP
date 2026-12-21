"""轨迹窗口是训练与保存的最小单位。"""

import math

from . import feedback, trajectory
from .config import Config, RankingConfig
from .environment import Environment
from .planner import Planner
from .search import settle
from .training import training_session


def trajectory_return(scores, event, progress_weight):
    """普通窗口取进展项均值，终止窗口再与末步锚点分数各占一半。"""
    if len(scores) < 2 or not all(map(math.isfinite, scores)):
        raise ValueError("expected an initial score and finite observed scores")
    # scores 含出发前和每步之后的分数。相邻两项 a、b 对应一次真实转移。
    # 每步进展取 b − progress_weight × a，截到 [−1, 1] 后再汇总。
    terms = [max(-1.0, min(1.0, b - progress_weight * a)) for a, b in zip(scores, scores[1:])]
    if event:
        # 命中锚点时用明确的成败信号替换最后一步进展，随后还会额外加权一次。
        terms[-1] = 1.0 if event > 0 else -1.0
    mean = math.fsum(terms) / len(terms)
    return (mean + terms[-1]) / 2 if event else mean


def _run_window(planner):
    env = planner.boundary.env
    # 一次窗口可能包含多个真实动作。下个窗口从本窗口结束时的 env.s 继续。
    planner.branch += 1
    scores = [float(env.score(env.s))]
    # 每次粗化对应一条 credit。新版仅为一次抽样保存决策，旧版按全部记录结算。
    pending, steps = [], []
    credit_count = 0
    before = len(planner.C.updates)
    length = min(planner.c.window, env.limit - env.steps)
    paired = planner.c.paired_feedback and planner.c.max_scales > 1
    if paired:
        # 固定比较的终点。若真实分支提前失败，对照分支仍可走到原定终点。
        until = min(env.limit, env.steps + length + env.feedback_extension(length))
        sample = (planner.branch - 1) % length
    for i in range(length):
        if paired and i <= sample:
            # 如果在抽样步之前终止，则比较最后一个实际执行的决策。
            shadow = feedback.fork(planner)
        # 建议先在这里暂停。进入 Planner.plan 看推演，跨过这一行看 decision。
        # 规划完成时 env.steps 仍不变，下一行 execute 才把真实环境推进一步。
        decision = planner.plan()
        if paired and i <= sample:
            selected = decision
        event = planner.execute(decision)
        credit_count += len(decision.credits)
        if not planner.c.paired_feedback:
            pending.extend(decision.credits)
        scores.append(float(env.score(env.s)))
        # state 是动作执行后的状态。passes 和 candidates 来自执行前的规划。
        steps.append(
            dict(
                action=decision.action,
                state=env.s.tolist(),
                event=event,
                score=scores[-1],
                passes=decision.passes,
                candidates=decision.candidates,
                verification=decision.verification,
            )
        )
        if event:
            break
    # R137 保留原窗口分数供跨版比较。实际训练只使用一对方向的差值。
    reward = trajectory_return(scores, event, planner.c.progress_weight)
    extra = {}
    if planner.c.paired_feedback:
        extra["pair"] = feedback.compare(planner, shadow, selected, until) if paired else None
    else:
        settle(planner, pending, reward)
    reason = "window" if len(steps) == planner.c.window else "horizon"
    return dict(
        **extra,
        steps=steps,
        branch=planner.branch,
        branch_reward=reward,
        credits=credit_count,
        c_updates=len(planner.C.updates) - before,
        event=event,
        close_reason="terminal" if event else reason,
    )


def run_episode(
    env: Environment,
    checkpoint,
    config: Config = Config(),
    *,
    source=None,
    initialize=False,
    planner_factory=Planner,
):
    """运行完整任务。优先恢复工作存档。仅新任务可显式选择 initialize=True。"""
    if env.steps or env.event(env.s):
        raise ValueError("expected a fresh environment with a nonterminal initial state")
    # 先确定最细格长和状态维度，再由 training_session 校验并载入匹配的 C 和树。
    planner = planner_factory(env, config)
    windows = []
    with training_session(planner, checkpoint, source=source, initialize=initialize) as (
        info,
        commit,
    ):
        # 第一次调试可在此检查 info['loaded'] 和 info['before']，确认读入了旧参数。
        planner.explore = config.paired_feedback
        # R156 一整个回合算一个窗口，其余版本保留原来的短窗口。
        collect = trajectory.collect if isinstance(config, RankingConfig) else _run_window
        while env.steps < env.limit and not env.event(env.s):
            windows.append(collect(planner))
            commit()
    return dict(
        steps=env.steps,
        score=float(env.score(env.s)),
        event=env.event(env.s),
        # 每次真实 step 也调用一次 predict。减去真实步数，得到其余动力学调用量。
        calls=env.calls - env.steps,
        precision=planner.h.tolist(),
        windows=windows,
        metrics=dict(planner.metrics),
        training=info,
    )

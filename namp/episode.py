"""轨迹窗口是训练与保存的最小单位。"""

import math

from .config import Config
from .environment import Environment
from .planner import Planner
from .search import settle
from .training import training_session


def trajectory_return(scores, event, progress_weight):
    """Mean of the realized step scores. An actual terminal event gets half the weight."""
    if len(scores) < 2 or not all(map(math.isfinite, scores)):
        raise ValueError("expected an initial score and finite observed scores")
    terms = [max(-1.0, min(1.0, b - progress_weight * a)) for a, b in zip(scores, scores[1:])]
    if event:
        terms[-1] = 1.0 if event > 0 else -1.0
    mean = math.fsum(terms) / len(terms)
    return (mean + terms[-1]) / 2 if event else mean


def _run_window(planner):
    env = planner.boundary.env
    planner.branch += 1
    scores = [float(env.score(env.s))]
    pending, steps = [], []
    before = len(planner.C.updates)
    for _ in range(min(planner.c.window, env.limit - env.steps)):
        decision = planner.plan()
        event = planner.execute(decision)
        pending.extend(decision.credits)
        scores.append(float(env.score(env.s)))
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
    reward = trajectory_return(scores, event, planner.c.progress_weight)
    settle(planner, pending, reward)
    reason = "window" if len(steps) == planner.c.window else "horizon"
    return dict(
        steps=steps,
        branch=planner.branch,
        branch_reward=reward,
        credits=len(pending),
        c_updates=len(planner.C.updates) - before,
        event=event,
        close_reason="terminal" if event else reason,
    )


def run_episode(
    env: Environment, checkpoint, config: Config = Config(), *, source=None, initialize=False
):
    """运行完整任务。优先恢复工作存档。仅新任务可显式选择 initialize=True。"""
    if env.steps or env.event(env.s):
        raise ValueError("expected a fresh environment with a nonterminal initial state")
    planner = Planner(env, config)
    windows = []
    with training_session(planner, checkpoint, source=source, initialize=initialize) as (
        info,
        commit,
    ):
        while env.steps < env.limit:
            window = _run_window(planner)
            commit()
            windows.append(window)
            if window["event"]:
                break
    return dict(
        steps=env.steps,
        score=float(env.score(env.s)),
        event=env.event(env.s),
        calls=env.calls - env.steps,
        precision=planner.h.tolist(),
        windows=windows,
        metrics=dict(planner.metrics),
        training=info,
    )

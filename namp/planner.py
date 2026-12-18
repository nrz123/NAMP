from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import fine, frontier, policy, regression, sampling, search
from .attention import AttentionPriorC
from .config import Config
from .dynamics import FineDynamics
from .environment import Environment
from .graph import action_key


@dataclass(frozen=True)
class Decision:
    root: int
    step: int
    action: tuple
    passes: list
    credits: list
    candidates: list
    verification: dict


class Planner:
    """一次连续任务的规划器。跨任务持久化由 run_episode 管理。"""

    def __init__(self, env: Environment, cfg: Config):
        self.c = cfg
        self.gamma = env.gamma  # 行为影响成本仍使用环境原有的标度
        self.layer_decay = self.gamma if cfg.layer_decay is None else cfg.layer_decay
        self.boundary = FineDynamics(env, cfg, np.random.default_rng(cfg.seed))
        self.actions = [action_key(a) for a in env.actions]
        self.d = len(self.boundary.frame.h)
        self.fine_exp = (0,) * self.d
        self.metrics = Counter()

        # 每步重建图和拟合缓存，候选决策只允许执行一次。
        self.plan_root = self._decision_ticket = None
        self.point_budget = cfg.budget
        self.row_cache = {}
        self.fit_cache = {}
        self.chain_cache = {}
        self.branch_anchors = set()

        # 同一条真实轨迹共享价值、访问记录和采样证据。
        self.value_cache = {}
        self.visits = defaultdict(Counter)
        self.stalls = 0
        self.observations = Counter()
        self.source_visits = Counter()
        self.observed_transitions = set()
        self.raw = {}
        self.offsets = {}
        self.gaussian_banks = {}
        self.local_residual = {}
        self.anchor_ids = {}

        # 跨案例持久化，按轨迹窗口更新。
        self.C = AttentionPriorC(self.d, cfg.c_window, cfg.seed)
        self.tree = {}
        self.branch = 0
        self.successful_directions = []

    def plan(self) -> Decision:
        """同一个真实根只搜索一次尺度。后续轮次重新选动作、建图和回传。"""
        self._decision_ticket = None
        self.row_cache.clear()
        self.fit_cache.clear()
        self.branch_anchors.clear()
        root = self.plan_root = self.boundary.root()
        step = self.boundary.env.steps
        passes = []
        path = None
        for iteration in range(self.c.value_iterations):
            self.chain_cache.clear()
            active, finest = fine.build(self, root)
            if path is None:
                levels, credits = search.select_path(self, finest)
                path = [level.exp.tolist() for level in levels[1:]]
            else:
                levels = frontier.rebuild_path(self, finest, path)
            levels = frontier.expand(self, active, levels)
            graph = levels[0]
            index = graph.root
            before = graph.read(index)
            regression.coarse_to_fine(self, levels)
            passes.append(
                dict(
                    search=iteration == 0,
                    priors=len(credits) if iteration == 0 else 0,
                    path=[g.exp.tolist() for g in levels[1:]],
                    nodes=[g.n for g in levels],
                    before=before,
                    after=graph.read(index),
                )
            )
            if passes[-1]["path"] != path:
                raise RuntimeError("grid scales changed within a decision")
        if self.boundary.root() != root or self.boundary.env.steps != step:
            raise RuntimeError("the real environment moved during planning")
        self._decision_ticket = self._choose_action(graph, step, passes, credits)
        return self._decision_ticket

    def _choose_action(self, graph, step, passes, credits):
        """最终动作使用最新细层 Q，依次考虑停滞保护和可选复核。"""
        index = graph.root
        scores = graph.scores(index)
        chosen = policy.execution_choice(self, graph, index, scores, int(np.argmax(scores)))
        chosen, verification = policy.verify_execution(self, graph, index, scores, chosen)
        action = graph.rows[index][chosen].action
        candidates = [(row.action, float(scores[j])) for j, row in enumerate(graph.rows[index])]
        return Decision(self.plan_root, step, action, passes, credits, candidates, verification)

    def execute(self, decision: Decision) -> int:
        """仅允许在原状态执行一次最新决策。这里只更新真实转移证据。"""
        if (
            decision is not self._decision_ticket
            or decision is None
            or decision.step != self.boundary.env.steps
            or decision.root != self.boundary.root()
        ):
            raise RuntimeError("stale or already executed decision")
        root, a = decision.root, decision.action
        self._decision_ticket = None
        target = self.boundary.step(a)
        sampling.record_transition(self, root, a, target)
        stalled = self.boundary.score(target) <= self.boundary.score(root) + 1e-12
        event = self.boundary.event(target)
        self.stalls = self.stalls + 1 if stalled and not event else 0
        return event

    def attach_values(self, graph):
        """图可以重建，价值表按尺度和整数格点在当前任务内保留。"""
        graph.store = self.value_cache.setdefault(tuple(graph.exp), {})
        policy.bind_bonus(self, graph)
        return graph

    @property
    def h(self):
        return np.array(self.boundary.frame.h)

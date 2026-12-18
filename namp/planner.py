from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import (
    diffusion,
    fine,
    frontier,
    policy,
    regression,
    sampling,
    search,
)
from .attention import AttentionPriorC
from .config import Config
from .coordinates import exponent, integer_vector, project
from .dynamics import FineDynamics
from .environment import Environment
from .graph import (
    DEAD,
    FAIL,
    GOAL,
    PRUNED,
    action_key,
    event_of,
    move,
    should_prune,
)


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
        # 最细层样本和局部真实反馈
        self.point_budget = cfg.budget
        self.row_cache = {}
        self.raw = {}
        self.visits = defaultdict(Counter)
        self.observations = Counter()
        self.source_visits = Counter()
        self.observed_transitions = set()
        self.branch_anchors = set()
        self.stalls = 0
        self.offsets = {}
        self.gaussian_banks = {}
        self.local_residual = {}
        self.anchor_ids = {}
        self.metrics = Counter()
        self.value_cache = {}
        self.plan_root = None
        self.chain_cache = {}
        self._decision_ticket = None
        self.actions = [action_key(a) for a in env.actions]
        self.boundary = FineDynamics(env, cfg, np.random.default_rng(cfg.seed))
        self.d = len(self.boundary.frame.h)
        self._fine_exp = (0,) * self.d
        self.C = AttentionPriorC(self.d, cfg.c_window, cfg.seed)
        self.tree = {}
        self.branch = 0
        self.successful_directions = []

    # 以下函数通过实例访问共享的采样缓存和链缓存。
    rawrow = fine.rawrow
    diffusion = diffusion.diffusion

    def plan(self):
        """同一个真实根只搜索一次尺度。后续轮次重新选动作、建图和回传。"""
        self._decision_ticket = None
        self.row_cache.clear()
        self.branch_anchors.clear()
        root = self.plan_root = self.boundary.root()
        step = self.boundary.env.steps
        passes = []
        path = None
        for iteration in range(self.c.value_iterations):
            self.chain_cache.clear()
            active, finest = fine.build(self, root)
            if path is None:
                levels, credits = search.select_path(self, finest, root)
                path = [level.exp.tolist() for level in levels[1:]]
            else:
                levels = frontier.rebuild_path(self, finest, path)
            levels = frontier.expand(self, active, levels, root)
            graph = levels[0]
            index = graph.root_index(root)
            before = graph.read(index)
            regression.coarse_to_fine(self, levels, root)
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
        scores = graph.scores(index)
        chosen = policy.execution_choice(self, graph, index, scores, int(np.argmax(scores)))
        chosen, verification = policy.verify_execution(self, graph, index, scores, chosen)
        action = graph.rows[index][chosen].action
        candidates = [(row.action, float(scores[j])) for j, row in enumerate(graph.rows[index])]
        self._decision_ticket = Decision(
            root, step, action, passes, credits, candidates, verification
        )
        return self._decision_ticket

    def execute(self, decision):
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
        samples = self.rawrow(root, a)
        source = self.point(root, self._fine_exp)
        key = self.row_key(root, a)
        prior = self.feat(root).copy()
        target = self.boundary.step(a)
        label = self.label_sample((target, 1, 0.0), source, self._fine_exp)
        known = any(
            self.label_sample((handle, 1, 0.0), source, self._fine_exp) == label
            for split in samples
            for handle in split
        )
        if self.b is not None:
            residual = self.feat(target) - self.b.predict(prior, np.asarray(a, float))
            n, old = self.local_residual.get(key, (0, np.zeros_like(residual)))
            self.local_residual[key] = (n + 1, (n * old + residual) / (n + 1))
            self.metrics["local_deterministic_B_corrections"] += 1
        # 单次反馈先清理对应行。达到分布校正门槛时再使整个源格点失效。
        self.raw.pop(key, None)
        stalled = self.boundary.score(target) <= self.boundary.score(root) + 1e-12
        self.stalls = self.stalls + 1 if stalled and not self.event(target) else 0
        self.source_visits[source] += 1
        evidence = (root, action_key(a), target)
        if evidence not in self.observed_transitions:
            self.observed_transitions.add(evidence)
            self.observations[source] += 1
        sampling.observe(self, source, prior)
        self.metrics["novel_outcomes"] += int(not known)
        return self.event(target)

    @property
    def h(self):
        return np.array(self.boundary.frame.h)

    @property
    def b(self):
        return self.boundary.b

    def event(self, k):
        return self.boundary.event(k)

    def feat(self, k):
        return self.boundary.local(k)  # continuous FINE lattice units, never physical

    def point(self, k, exp):
        if any(exponent(exp, self.d)):
            raise ValueError("raw observation may only be projected to finest grid")
        return self.boundary.point(k)

    project_point = staticmethod(project)

    def anchor_id(self, point):
        """Opaque provenance token, not a fine coordinate exported to coarse."""
        k = integer_vector(point, self.d)
        if k not in self.anchor_ids:
            self.anchor_ids[k] = len(self.anchor_ids)
        return self.anchor_ids[k]

    def point_count(self, active):
        return len({self.point(k, self._fine_exp) for k in active})

    def cell_key(self, k):
        """One law per vertex, independent of which real witness discovered it."""
        return (
            self.point(k, self._fine_exp),
            int(self.c.samples),
            float(self.c.gaussian_sigma),
        )

    def row_key(self, k, a):
        return (self.cell_key(k), action_key(a))

    def primitive(self, k, a):
        r = self.rawrow(k, a)
        if self.c.effect == 0 or not any(a):
            return [[(j, 1, 0.0) for j in split] for split in r]
        zero = action_key(np.zeros(len(a)))
        neutral = self.rawrow(k, zero)
        if len(neutral[0]) < len(r[0]):
            sampling.ensure(self, k, zero, len(r[0]))
        # Paired counterfactual on exactly the SAME Gaussian sample (not
        # comparison against an unrelated mean position).
        return [
            [(j, 1, self.effect(j, z)) for j, z in zip(sp, ns)] for sp, ns in zip(r, neutral)
        ]

    def effect(self, j, neutral):
        return float(
            np.mean(np.abs(self.feat(j) - self.feat(neutral)) >= self.c.effect_threshold)
        )

    def label_sample(self, item, source, exp):
        j, t, _ = item
        e = self.event(j)
        return (move(source, self.point(j, exp), GOAL if e == 1 else FAIL if e else None), t)

    def attach_values(self, graph, root=None):
        if root is None:
            root = self.plan_root
        if graph.source_exp is None:
            graph.root = graph.ix.get(root, graph.root)
        graph.store = self.value_cache.setdefault(tuple(graph.exp), {})
        policy.bind_bonus(self, graph)
        return graph

    def prune_label(self, label, weight, zero):
        # 终止事件即使概率低也保留。
        if event_of(label) in (GOAL, FAIL):
            return False
        return should_prune(label, weight, self.c.prune, zero)

    def effective_law(self, law):
        """Keep all mass including stopped labels; never renormalize."""
        zero = ("delta", (0,) * self.d)
        if law.get((zero, 1), 0.0) >= 1 - 1e-12:
            return {(DEAD, 1): 1.0}
        out = Counter()
        for (lab, t), w in law.items():
            dest = PRUNED if self.prune_label(lab, w, zero) else lab
            out[(dest, t)] += w
        if not np.isclose(sum(out.values()), 1, atol=1e-10):
            raise AssertionError("effective mass")
        return dict(out)

    def partition(self, active, exp):
        if np.any(exp):
            raise ValueError("only fine witnesses may be partitioned")
        buckets = defaultdict(list)
        for k in dict.fromkeys(active):
            buckets[self.point(k, exp)].append(k)
        return list(buckets.values())

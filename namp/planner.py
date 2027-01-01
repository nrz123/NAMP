from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import calibration, fine, frontier, policy, regression, sampling, search, uncertainty
from .abstraction import abstract_model
from .attention import AttentionPriorC
from .config import Config
from .diffusion import diffuse
from .dynamics import FineDynamics
from .environment import Environment
from .graph import action_key
from .inheritance import MultiscaleMemory
from .puct import PUCT


@dataclass(frozen=True)
class Decision:
    root: int  # 本次决策所依据的连续状态编号，可用 boundary.point(root) 查细格点
    step: int  # 决策前已执行的真实步数
    action: tuple  # 最终交给环境的连续控制向量
    passes: list  # 每轮完整迭代的尺度、节点数和根价值变化
    credits: list  # 按迭代、层级顺序保存各次粗化的选择记录，留到轨迹窗口结束再训练
    candidates: list  # 按原顺序保存的 (候选动作, Q 值)
    verification: dict  # 执行前复核的原选择、未知质量、试算结果及开销


class Planner:
    """一次连续任务的规划器。跨任务持久化由 run_episode 管理。"""

    def __init__(self, env: Environment, cfg: Config):
        self.c = cfg
        self.gamma = env.gamma  # 行为影响成本仍使用环境原有的标度
        self.layer_decay = self.gamma if cfg.layer_decay is None else cfg.layer_decay
        # 通过 boundary 在连续状态和最细格点之间转换。粗层只看整数坐标和离散规律。
        self.boundary = FineDynamics(env, cfg, np.random.default_rng(cfg.seed))
        self.actions = [action_key(a) for a in env.actions]
        self.d = len(self.boundary.frame.h)
        # 第 j 维格长 = h[j] × 2**exp[j]。最细尺度各维指数均为 0。
        self.fine_exp = (0,) * self.d
        self.metrics = Counter()

        # 每步重建图和拟合缓存，候选决策只允许执行一次。
        self.plan_root = self._decision_ticket = None
        self.point_budget = cfg.budget
        self.root_target = None
        self.row_cache = {}
        self.fit_cache = {}
        self.chain_cache = {}
        self.branch_anchors = set()

        # 同一条真实轨迹共享价值、访问记录和采样证据。
        self.value_cache = {}
        # 旧的绝对回报模式只供历史轨迹重放，不能把同一奖励发给每轮搜索。
        self.memory = MultiscaleMemory() if cfg.dynamic_scales and cfg.paired_feedback else None
        # visits 统计链展开次数，用于探索。下面的 observations 只数去重的真实转移。
        self.visits = defaultdict(Counter)
        self.replay_escape = False
        self.stalls = 0
        self.observations = Counter()
        self.source_visits = Counter()
        self.observed_transitions = set()
        self.raw = {}
        self.offsets = {}
        self.sample_banks = {}  # 同一细格点的各个动作复用两组源样本
        self.local_residual = {}
        self.anchor_ids = {}

        # 跨案例持久化，按轨迹窗口更新。
        self.C = AttentionPriorC(self.d, cfg.c_window, cfg.seed)
        # 键由尺度、稀疏首达概率和有序候选方向组成。值只保留节点的历史统计。
        self.tree: dict[tuple, PUCT] = {}
        self.legacy = {}  # 旧窗口回报单列，仅参与构造方向先验
        self.explore = False  # 评测和直接调用 plan 默认不探索
        self.branch = 0
        self.successful_directions = []

    def plan(self, *, alternative_level=None) -> Decision:
        """每轮重建链、回传价值。全部迭代结束后才选择实际动作。"""
        self._decision_ticket = self.root_target = None
        self.row_cache.clear()
        self.fit_cache.clear()
        self.branch_anchors.clear()
        root = self.plan_root = self.boundary.root()
        step = self.boundary.env.steps
        screen = getattr(getattr(self, "increment", None), "screen", None)
        if screen is not None and alternative_level is None and not self.explore:
            self.chain_cache.clear()
            decision = screen(self)
            if self.boundary.root() != root or self.boundary.env.steps != step:
                raise RuntimeError("the real environment moved during screening")
            if decision is not None:
                self._decision_ticket = decision
                return decision
        passes, credits, attempts = [], [], Counter()

        for _ in range(self.c.value_iterations + self.c.root_extra_iterations):
            previous = passes[-1]["path"] if passes else None
            levels, path, rescan = self._build_levels(previous, credits, alternative_level)
            graph = levels[0]
            before = graph.read(graph.root)
            vector = getattr(graph.store, "vector", None)
            if vector is not None:
                state = graph.points[graph.root]
                prior = vector(state)
            depths = regression.coarse_to_fine(self, levels)
            if path != [g.exp.tolist() for g in levels[1:]]:
                raise RuntimeError("grid scales changed within a decision")
            passes.append(
                dict(
                    search=rescan,
                    priors=len(path) if rescan else 0,
                    path=path,
                    nodes=[g.n for g in levels],
                    depths=depths,
                    before=before,
                    after=graph.read(graph.root),
                )
            )
            if vector is not None:
                result = vector(state)
                passes[-1].update(
                    before_vector=(prior.negative, prior.positive),
                    after_vector=(result.negative, result.positive),
                )
            if self.memory is not None:
                self.metrics["prior_calls"] += len(path)
                self.metrics["path_changes"] += int(previous is not None and path != previous)
            if self.c.root_extra_iterations and not self._schedule_pass(
                graph, passes, attempts
            ):
                break

        self.root_target = None
        if self.boundary.root() != root or self.boundary.env.steps != step:
            raise RuntimeError("the real environment moved during planning")
        self._decision_ticket = self._choose_action(graph, step, passes, credits)
        if screen is not None:
            self.metrics["full"] += 1
            a = self._decision_ticket.action
            self._decision_ticket.verification["expected"] = self.boundary.state(
                self.root_predictions[a]
            ).copy()
        return self._decision_ticket

    def _build_levels(self, previous, credits, alternative_level):
        """从细链出发逐级粗化。历史固定尺度模式复用首轮路径。"""
        rescan = self.memory is not None or previous is None
        path = [] if rescan else previous.copy()
        if rescan:
            self.metrics["direction_searches"] += 1
        if self.memory is not None:
            self.memory.begin()
        self.chain_cache.clear()
        active, graph, chain = fine.build(self, self.plan_root)
        if self.memory is not None:
            self.memory.mass = {graph.points[i]: m for i, m in chain["arrivals"].items()}

        levels = [graph]
        for level in range(self.c.max_scales - 1 if rescan else len(path)):
            if rescan:
                credit = search.choose_direction(self, graph, chain)
                if credit is None:
                    break
                # 整次决策中的第 alternative_level 次选择才切换对照方向。
                if len(credits) == alternative_level:
                    credit = credit.alternative()
                credits.append(credit)
                path.append((graph.exp + credit.direction).tolist())

            if hasattr(graph, "coarse_view"):
                view = graph.coarse_view(self, chain)
            else:
                view = graph.law_view(chain["selected"])
            graph = abstract_model(self, view, path[level])
            levels.append(graph)
            chain = (
                graph.project_chain(self, chain)
                if hasattr(graph, "project_chain")
                else diffuse(self, graph)
            )

        if getattr(self, "engine", None) != "direct":
            additions = frontier.find_additions(self, levels)
            if additions:
                active.extend(additions)
                levels = [fine.model(self, active)]
                for scale in path:
                    levels.append(abstract_model(self, levels[-1].law_view(), scale))
        return levels, path, rescan

    def _schedule_pass(self, graph, passes, attempts):
        """基础轮次先记录覆盖率。继承值参与评分，仍可请求本层推演。"""
        record = passes[-1]
        pending = policy.root_missing(graph)
        record.update(missing=pending, target=self.root_target)
        if hasattr(graph.store, "covered") and not self.replay_escape:
            pending = record["pending"] = policy.root_pending(graph)
        if len(passes) < self.c.value_iterations:
            return True

        schedule = getattr(self, "root_scheduler", None)
        self.root_target = (
            policy.next_root_action(graph, pending, len(self.actions), attempts)
            if schedule is None
            else schedule(self, graph, passes, attempts)
        )
        if self.root_target is None:
            return False
        attempts[self.root_target] += 1
        return True

    def _root_scores(self, graph, missing):
        index = graph.root
        # scores[j] 是第 j 个候选的 Q。可选的执行复核在评分完成之后进行。
        scores = uncertainty.estimates(graph, index, self.c, self.layer_decay)
        if self.c.root_extra_iterations:
            # 细图每条边历时一步。到上限仍缺值的概率按失败价值 −1 保守评分，
            # 不把临时估计写回格点表，不改变扩散概率或已赋的零值。
            scores = scores - self.layer_decay * np.asarray(missing)
        support = getattr(getattr(self, "increment", None), "support_root", None)
        if support is not None:
            support(self, graph, scores)
        # RiskConfig 先在格点 Q 上扣除不确定性。场景提供的上界最后施加，防止校准重新抬分。
        risk = None
        if hasattr(graph, "variance"):
            scores, risk = uncertainty.adjust(self, graph, scores)
        width = getattr(self.boundary.env, "root_reward_width", None)
        if width is not None:
            scores = calibration.calibrate(self, graph, scores, width)
        if risk is not None:
            scores = uncertainty.guard(self, graph, scores, risk)
        return scores, risk

    def _choose_action(self, graph, step, passes, credits):
        """最终动作使用最新细层 Q 和可选复核。"""
        index = graph.root
        scores, risk = self._root_scores(graph, passes[-1].get("missing"))
        blend = None
        if getattr(self, "action_blend", None) is not None:
            from .weighted import final_control

            graph, scores, risk, chosen, blend = final_control(self, graph, scores, risk)
        else:
            ranking = graph.mask_stopped(index, scores.copy())
            chosen = int(np.argmax(ranking))
        if self.replay_escape:  # Archived controllers only.
            chosen = policy.execution_choice(self, graph, index, scores, chosen)
        refine = getattr(getattr(self, "increment", None), "refine_root", None)
        if refine is not None:
            graph, scores, risk = refine(self, graph, scores, risk)
        review = getattr(self, "review_action", None)
        if review is not None:
            chosen, report = review(self, graph, scores, chosen)
        chosen, verification = policy.verify_execution(self, graph, index, scores, chosen)
        if review is not None:
            verification["continuation"] = report
        if hasattr(graph, "action_vectors"):
            verification["q_vectors"] = graph.action_vectors(index)
        if risk is not None:
            verification["risk"] = risk
        if blend is not None:
            verification["blend"] = blend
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
        # 真实动作执行一次后，旧决策立即失效。此处只校正动力学证据，C 和树稍后结算。
        target = self.boundary.step(a)
        sampling.record_transition(self, root, a, target)
        event = self.boundary.event(target)
        remember = getattr(self, "remember_route", None)
        if remember is not None:
            remember(self, decision, event)
        if self.replay_escape:
            stalled = self.boundary.score(target) <= self.boundary.score(root) + 1e-12
            self.stalls = self.stalls + 1 if stalled and not event else 0
        return event

    def attach_values(self, graph):
        """图可以重建，价值表按尺度和整数格点在当前任务内保留。"""
        # setdefault 让同尺度的新图引用原字典。持久键是格点坐标，图内行号可能变化。
        if self.memory is None:
            graph.store = self.value_cache.setdefault(tuple(graph.exp), {})
        else:
            self.memory.attach(self, graph)
        policy.bind_bonus(self, graph)
        return graph

    @property
    def h(self):
        return np.array(self.boundary.frame.h)

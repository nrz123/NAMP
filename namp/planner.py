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
        """每轮从最新细链逐级搜索。alternative_level 为本次决策中的扁平搜索序号。"""
        self._decision_ticket = None
        self.row_cache.clear()
        self.fit_cache.clear()
        self.branch_anchors.clear()
        # root 标识精确的出发状态。下面的 graph.root 是它在当前图中的行号。
        root = self.plan_root = self.boundary.root()
        step = self.boundary.env.steps
        passes = []
        # path 存从细到粗的尺度指数，不记录运动经过的格点。每轮从空路径开始。
        path = []
        credits = []
        self.root_target = None
        attempts = Counter()
        for iteration in range(self.c.value_iterations + self.c.root_extra_iterations):
            # 第 1 步  根据最新价值重新建细图。清空上一轮链缓存，保留 value_cache。
            # active 是连续状态编号列表，finest 将落在同一格点的状态合并为一个节点。
            rescan = self.memory is not None or iteration == 0
            if rescan:
                path = []
                self.metrics["direction_searches"] += 1
            if self.memory is not None:
                self.memory.begin()
            self.chain_cache.clear()
            active, finest, fine_chain = fine.build(self, root)

            if self.memory is not None:
                self.memory.mass = {
                    finest.points[i]: m for i, m in fine_chain["arrivals"].items()
                }

            # 第 2 步  C 和 PUCT 每次只选一级。下一次必须读取刚建好的粗链。
            levels = [finest]
            chain = fine_chain
            expansions = self.c.max_scales - 1 if rescan else len(path)
            for level in range(expansions):
                graph = levels[-1]
                if rescan:
                    credit = search.choose_direction(self, graph, chain)
                    if credit is None:  # 所有维度都已达到格长上限
                        break
                    if len(credits) == alternative_level:
                        # 对照分支只干预这一级。下一层照常读取新建的粗链。
                        credit = credit.alternative()
                    credits.append(credit)
                    # direction 是本级增量，path[level] 是下一张图的累计格长指数。
                    path.append((graph.exp + credit.direction).tolist())

                # 用当前链实际选中的行为建粗图。下一次选方向要读这张粗图的链。
                view = graph.law_view(chain["selected"])
                coarse = abstract_model(self, view, path[level])
                levels.append(coarse)
                if hasattr(coarse, "project_chain"):
                    chain = coarse.project_chain(self, chain)
                else:
                    chain = diffuse(self, coarse)

            # 第 3 步  仅在粗层请求到新细格点时，按原尺度重新投影补点后的图。
            additions = (
                []
                if getattr(self, "engine", None) == "direct"
                else frontier.find_additions(self, levels)
            )
            if additions:
                active.extend(additions)
                levels = [fine.model(self, active)]
                for scale in path:
                    levels.append(abstract_model(self, levels[-1].law_view(), scale))

            graph = levels[0]
            index = graph.root
            before = graph.read(index)
            # 第 4 步  在此按 F8，比较 before 和 graph.read(index)，看根点的 V 如何更新。
            depths = regression.coarse_to_fine(self, levels)
            passes.append(
                dict(
                    search=rescan,
                    priors=len(path) if rescan else 0,
                    path=[g.exp.tolist() for g in levels[1:]],
                    nodes=[g.n for g in levels],
                    depths=depths,
                    before=before,
                    after=graph.read(index),
                )
            )
            if self.memory is not None:
                self.metrics["prior_calls"] += len(path)
                self.metrics["path_changes"] += int(
                    iteration > 0 and path != passes[-2]["path"]
                )
            # 仅检查本轮补点重建没有错用尺度。轮间允许路径相同或不同。
            if passes[-1]["path"] != path:
                raise RuntimeError("grid scales changed within a decision")
            if self.c.root_extra_iterations:
                missing = policy.root_missing(graph)
                # Inherited estimates still enter Q. Only local backups or anchors
                # settle the expansion request. Keep the existing extra-pass cap.
                passes[-1].update(missing=missing, target=self.root_target)
                pending = missing
                if hasattr(graph.store, "covered") and not self.replay_escape:
                    pending = policy.root_pending(graph)
                    passes[-1]["pending"] = pending
                if iteration + 1 >= self.c.value_iterations:
                    schedule = getattr(self, "root_scheduler", None)
                    if schedule is None:
                        self.root_target = policy.next_root_action(
                            graph, pending, len(self.actions), attempts
                        )
                    else:
                        self.root_target = schedule(self, graph, passes, attempts)
                    if self.root_target is None:
                        break
                    attempts[self.root_target] += 1
        self.root_target = None
        if self.boundary.root() != root or self.boundary.env.steps != step:
            raise RuntimeError("the real environment moved during planning")
        # 所有迭代结束后才选一次真实动作。下一站是 _choose_action，再回到 _run_window。
        self._decision_ticket = self._choose_action(graph, step, passes, credits)
        return self._decision_ticket

    def _root_scores(self, graph, missing):
        index = graph.root
        # scores[j] 是第 j 个候选的 Q。可选的执行复核在评分完成之后进行。
        scores = uncertainty.estimates(graph, index, self.c, self.layer_decay)
        if self.c.root_extra_iterations:
            # 细图每条边历时一步。到上限仍缺值的概率按失败价值 −1 保守评分，
            # 不把临时估计写回格点表，不改变扩散概率或已赋的零值。
            scores = scores - self.layer_decay * np.asarray(missing)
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
        chosen, verification = policy.verify_execution(self, graph, index, scores, chosen)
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

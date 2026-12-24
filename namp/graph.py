"""单个尺度的转移图、只读跨层数据和即时价值表。"""

import math
from collections import Counter
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from .coordinates import exponent, integer_vector, offset, shift

# GOAL、FAIL 是环境给出的正负锚点。其他事件用于说明某部分概率为何停止扩散。
# UNKNOWN 表示未知终止信息，DEAD 表示停止，PRUNED 是剪枝，REPEAT 是重复到达。
GOAL = ("event", 1)
FAIL = ("event", -1)
UNKNOWN = ("event", 0)
DEAD = ("event", 2)
PRUNED = ("event", 3)
REPEAT = ("event", 4)


# 例如从 (2, 1) 走到 (3, 1)，普通标签记录 ('delta', (1, 0))。
# 如果目标是锚点，标签还会带上事件，这样跨尺度投影也能保留终止信息。
def move(src, dst, event=None):
    return ("delta", offset(src, dst)) if event is None else ("delta", offset(src, dst), event)


def event_of(lab):
    if lab[0] == "event":
        return lab
    if lab[0] == "delta" and len(lab) == 3:
        return lab[2]
    return None


def action_key(a):
    return tuple(np.round(np.asarray(a, float), 7))


def effective_law(law, threshold):
    """停止和剪枝质量单列记账。终止锚点保留，不归一化。"""
    out = Counter()
    for (label, duration), weight in law.items():
        # 概率再小的成功或失败锚点也保留。只有普通转移才进入下面的筛选。
        if event_of(label) is None:
            if label[0] == "delta" and not any(label[1]):
                if duration == 1 and weight >= 1 - 1e-12:
                    return {(DEAD, 1): 1.0}
            elif weight < threshold:
                label = PRUNED
        out[label, duration] += weight
    if not math.isclose(sum(out.values()), 1, abs_tol=1e-10, rel_tol=1e-5):
        raise AssertionError("effective mass")
    return dict(out)


def discounted_coefficients(probabilities, decay: float) -> dict:
    """每条转移按持续步数折扣一次。概率分布本身保留原值。"""
    weights = Counter()
    for (label, duration), probability in probabilities.items():
        # 概率 0.4、历时 2 步、每步衰减 0.9 时，回传权重为 0.4 × 0.9² = 0.324。
        weights[label] += 0.0 if label == DEAD else decay**duration * probability
    return dict(weights)


@dataclass
# 阅读时先看 action、prob 和 cost，分别回答选什么、会去哪里、要付出多少成本。
class Row:
    action: tuple
    # (格点增量或终止事件, 持续步数) -> 概率
    prob: dict
    coefficient: dict  # 位移或事件对应的折扣权重
    cost: float
    front: dict  # 细层存样本编号，粗层仅存相邻下层的边编号及份额
    anchors: set
    validation: dict  # 第二组样本用于风险评估，不作扩张门控
    inferred: bool = False  # True 表示含有邻居插值得到的规律
    support: float = 1.0
    raw: dict | None = None
    raw_validation: dict | None = None
    # 与原始转移同键，保存各边的概率加权、折扣后即时奖励。普通后继仍然参与扩散。
    rewards: dict = field(default_factory=dict)
    samples: int = 1  # 直接转移估计的样本数，向粗层投影时不增加

    validation_rewards: dict = field(default_factory=dict)

    @property
    def stopped(self):
        """A terminal event in the same cell still carries its signed value."""
        return len(self.coefficient) == 1 and DEAD in self.coefficient

    @property
    def law(self):
        # 投影时优先取原始规律。多条小概率边投到同一个粗点后，合计质量可能超过剪枝阈值。
        return self.prob if self.raw is None else self.raw

    @property
    def holdout(self):
        return self.validation if self.raw_validation is None else self.raw_validation


@dataclass(frozen=True)
class ChildEdge:
    """跨层只传相邻下层的边编号，物理样本仅在细层解析。"""

    source: int
    row_id: int  # 只在下层源点有效的候选行号
    label: tuple
    duration: int


@dataclass(frozen=True)
class LawRow:
    row_id: int
    prob: dict
    validation: dict
    anchors: frozenset
    inferred: bool = False
    rewards: dict = field(default_factory=dict)
    samples: int = 1


def _valid_index(index):
    return (
        isinstance(index, Integral) and not isinstance(index, (bool, np.bool_)) and index >= 0
    )


@dataclass(frozen=True)
class LawView:
    """粗层唯一接收的下层信息。仅含离散坐标、规律及即时奖励，不含物理状态或估计价值。"""

    exp: tuple
    points: tuple
    rows: tuple
    root: int
    offset: tuple = ()

    def __post_init__(self):
        dim = len(exponent(self.exp))
        pts = tuple(integer_vector(k, dim) for k in self.points)
        if not pts or len(set(pts)) != len(pts) or len(self.rows) != len(pts):
            raise ValueError("one selected law per unique local lattice point required")
        if not _valid_index(self.root) or self.root >= len(pts):
            raise ValueError("invalid local root index")
        for r in self.rows:
            if not isinstance(r, LawRow):
                raise TypeError("expected selected local LawRow")
            ids = (r.row_id, *r.anchors)
            if not all(map(_valid_index, ids)):
                raise ValueError(
                    "row and anchor evidence IDs must be opaque nonnegative integers"
                )
            for edge, reward in r.rewards.items():
                if edge not in r.prob or event_of(edge[0]) or not math.isfinite(reward):
                    raise ValueError("waypoint rewards require finite, nonterminal evidence")
            for law in (r.prob, r.validation):
                if not law:
                    raise ValueError(
                        "selected law requires nonempty training and validation distributions"
                    )
                for (lab, t), w in law.items():
                    if not isinstance(t, Integral) or t < 1:
                        raise ValueError("duration must be a positive integer")
                    if lab[0] == "delta":
                        if len(lab) not in (2, 3):
                            raise ValueError("invalid spatial delta label")
                        integer_vector(lab[1], dim)
                        if len(lab) == 3 and lab[2] not in (GOAL, FAIL, UNKNOWN):
                            raise ValueError("invalid spatial event")
                    elif lab not in (GOAL, FAIL, UNKNOWN, DEAD, PRUNED, REPEAT):
                        raise ValueError("invalid non-spatial event")
                    if not math.isfinite(w) or w < 0:
                        raise ValueError("invalid probability mass")
                # 停止分支已单独记账，计算总质量时也要包含它们。
                # 此处只检查总量，不对剩余分支归一化或补齐质量。
                if not math.isclose(sum(law.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError("law mass including stopped events must be one")


def stopped_cells(rows):
    """Only cells whose every transition is a self-loop have a fixed ordinary value."""
    return [all(label == DEAD for row in choices for label, _ in row.prob) for choices in rows]


class Model:
    """在建图时索引转移，评分时读取最新价值。变更概率行时应重建图。

    D 存图内折扣系数，b 存锚点贡献减去成本。
    图外的普通坐标仍可能在持久价值表中有值，需要单独查表。
    """

    def __init__(
        self,
        groups,
        rows,
        exp,
        point_ids,
        source_exp=None,
        root_index=0,
    ):
        self.groups = groups
        self.rows = rows
        self.exp = np.array(exponent(exp))
        self.points = [self.node_key(x) for x in point_ids]
        self.point_ix = {k: i for i, k in enumerate(self.points)}
        if not self.points or len(self.points) != len(groups) or len(rows) != len(groups):
            raise ValueError("point, group and row counts must agree")
        if len(self.point_ix) != len(self.points):
            raise ValueError("duplicate lattice point")
        if any(not rs for rs in rows):
            raise ValueError("every modeled point requires a candidate row")
        if not _valid_index(root_index) or root_index >= len(self.points):
            raise ValueError("invalid local root index")
        self.source_exp = None if source_exp is None else exponent(source_exp, len(self.exp))
        self.offset = (0,) * len(self.exp)
        self.cache_key = tuple(self.exp)
        self.hints = {}  # 跨分区估计仅供前向选行，不能让未知后继冒充已赋值点。
        self.hint_sources = {}
        self.store = {}
        self.root = root_index
        self.bonus = None
        self.root_choice = None  # 仅补算时指定前向扩散行，不影响回传和最终执行的 argmax
        self.lower_selected_rows = ()
        self.n = len(groups)
        self.maxa = max(map(len, rows))
        self._index_rows()

    def node_key(self, point):
        return integer_vector(point, len(self.exp))

    def _index_rows(self) -> None:
        rows = self.rows
        # D[i, a, j] 表示在 i 选第 a 个行为时，后继 j 的 V 在 Q 中占多大权重。
        # D 的形状为 (格点数, 最大候选数, 格点数)。b 与候选动作表形状相同。
        self.D = np.zeros((self.n, self.maxa, self.n))
        # 各格点候选数可不同，未填入的动作永远不能赢得 argmax。
        self.b = np.full((self.n, self.maxa), -np.inf)
        # 图拓扑在一次构造后固定；跨轮改动的是 store 中的价值。
        self._outside = [[] for _ in rows]
        self._dead = stopped_cells(rows)
        for i, choices in enumerate(rows):
            for a, row in enumerate(choices):
                self._index_row(i, a, row)

    def _validate_label(self, label, name):
        if label[0] == "delta":
            integer_vector(label[1], len(self.exp))
        elif label[0] != "event":
            raise ValueError(f"{name} must use delta")

    def _index_row(self, i: int, a: int, row: Row) -> None:
        """将一条行为的折扣权重拆成图内、终止和图外三部分。"""
        self.b[i, a] = -row.cost
        # 只计入本尺度保留的边。奖励已乘样本概率，不能再乘一次转移概率。
        for edge, reward in row.rewards.items():
            if edge in row.prob:
                self.b[i, a] += reward
        for law in (row.prob, row.validation, row.front):
            for label, _ in law:
                self._validate_label(label, "spatial transition")
        for label, weight in row.coefficient.items():
            self._validate_label(label, "value coefficient")
            target = self.resolve(i, label)
            if target[0] == "known":
                self.D[i, a, target[1]] += weight
            # 正负锚点的值固定为 +1 和 −1，直接计入 b，普通后继则在每次评分时读取最新 V。
            elif target == GOAL:
                self.b[i, a] += weight
            elif target == FAIL:
                self.b[i, a] -= weight
            # 普通后继不在本轮图中时，保留其坐标和权重，稍后到同尺度价值表里查。
            elif target[0] == "unknown":
                self._outside[i].append((a, target[1], weight))

    def resolve(self, i, lab):
        """同一条转移在不同的图中可能指向图内节点或图外坐标。"""
        if lab[0] != "delta":
            return lab
        # 优先判定锚点。即使终止样本和普通样本落在同一格点，也要分别记账。
        if event_of(lab) is not None:
            return event_of(lab)
        pt = shift(self.points[i], lab[1])
        return ("known", self.point_ix[pt]) if pt in self.point_ix else ("unknown", pt)

    def forward_row(self, i, j):
        """Transition law for propagation. Backups still compare individual actions."""
        return self.rows[i][j]

    def law_view(self, chosen=None):
        """每个格点只导出一条选中的运动规律。"""
        if chosen is None:
            chosen = self.plan_select()
        out = []
        for i, j in enumerate(chosen):
            r = self.forward_row(i, int(j))
            out.append(
                LawRow(
                    int(j),
                    dict(r.law),
                    dict(r.holdout),
                    frozenset(r.anchors),
                    r.inferred,
                    dict(r.rewards),
                    r.samples,
                )
            )
        return LawView(tuple(self.exp), tuple(self.points), tuple(out), self.root, self.offset)

    filter_self_loops = False
    stopped_value = None  # Pre-regional and historical planners keep their old rule.

    def mask_stopped(self, i, scores):
        """Mask only the temporary ranking vector. Keep Q finite for backups and audits.

        An all-stopped cell has no policy. Index zero is a structural placeholder
        for its zero-mass continuation in the forward and projection APIs.
        """
        if self.filter_self_loops and not self.dead(i):
            for j, row in enumerate(self.rows[i]):
                if row.stopped:
                    scores[j] = -np.inf
        return scores

    def dead(self, i):
        return self._dead[i]

    def stopped_boundary(self, i):
        """An incoming edge can use this value even at the last unexpanded layer."""
        if self.stopped_value is None or i is None or not self.dead(i):
            return None
        fixed = self.regions.anchor(self.points[i])
        return self.stopped_value if fixed is None else fixed

    def read(self, i):
        boundary = self.stopped_boundary(i)
        if boundary is not None:
            return boundary
        if self.dead(i) and not hasattr(self, "regions"):
            return 0.0
        return float(self.store.get(self.points[i], 0.0))

    def assigned(self, i):
        # 距离初值不代表已赋值，已写入的零值仍算已赋值。
        return self.stopped_boundary(i) is not None or self.points[i] in self.store

    def values(self):
        return np.array([self.read(i) for i in range(self.n)])

    def scores(self, i=None, values=None):
        """整图批量评分或单点回传，共用 Q = D @ V + b 和图外价值查询。"""
        values = self.values() if values is None else values
        if i is not None:
            return self._add_outside(i, self.D[i] @ values + self.b[i])
        # @ 沿 D 的最后一维与 V 做点积。q[i, a] 还缺图外已赋值后继的贡献，下面逐行加上。
        q = self.D @ values + self.b
        for j in range(self.n):
            self._add_outside(j, q[j])
        return q

    def _add_outside(self, i, q):
        for action, target, weight in self._outside[i]:
            q[action] += weight * self.store.get(target, 0.0)
        return q

    def plan_select(self):
        """扩散和规律导出使用探索奖励，价值回传和动作拟合使用纯 Q。"""
        values = None
        if self.hints:
            values = self.values()
            for i, value in self.hints.items():
                values[i] = value
        q = self.scores(values=values)
        if self.filter_self_loops:
            for i in range(self.n):
                self.mask_stopped(i, q[i])
        chosen = np.argmax(q if self.bonus is None else q + self.bonus, axis=1)
        if self.root_choice is not None:
            chosen[self.root] = self.root_choice
        return chosen

    def best_action(self, index, values):
        scores = self.scores(index, values)
        action = int(np.argmax(self.mask_stopped(index, scores)))
        return action, float(scores[action])

    def stopped_update(self, p):
        """Return the boundary value and historical weight for a stopped cell."""
        if self.stopped_value is not None:
            return self.stopped_value, 0.0
        return 0.0, 0.0 if self.filter_self_loops else p

    def assign(self, i, new, p, variance=0.0):
        """只在已有值时融合。已赋值的 0 也算已有值。"""
        if hasattr(self, "regions"):
            if self.dead(i):
                new, p = self.stopped_update(p)
                variance = 0.0
            return self.regions.update_region(self.points[i], new, p, variance)
        if self.dead(i):
            new = 0.0
        elif self.assigned(i):
            # p 是旧值权重。例如旧值 0.2、新估计 0.6、p=0.5，融合结果为 0.4。
            new = p * self.read(i) + (1 - p) * new
        self.store[self.points[i]] = float(new)
        return float(new)

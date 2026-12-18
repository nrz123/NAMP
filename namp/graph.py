"""单个尺度的转移图、只读跨层数据和即时价值表。"""

import math
from collections import Counter
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .coordinates import exponent, integer_vector, offset, shift

GOAL = ("event", 1)
FAIL = ("event", -1)
UNKNOWN = ("event", 0)
DEAD = ("event", 2)
PRUNED = ("event", 3)
REPEAT = ("event", 4)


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


def should_prune(label, probability, threshold, zero):
    """保留普通零增量和停止质量；剪枝不对其他目标重新归一化。"""
    return (
        probability < threshold
        and label != zero
        and label not in (DEAD, PRUNED, REPEAT, UNKNOWN)
    )


def discounted_coefficients(probabilities, decay: float) -> dict:
    """每条转移按持续步数折扣一次。概率分布本身保留原值。"""
    weights = Counter()
    for (label, duration), probability in probabilities.items():
        weights[label] += 0.0 if label == DEAD else decay**duration * probability
    return dict(weights)


@dataclass
class Row:
    action: tuple
    # (integer delta label, duration) -> probability; event labels are non-spatial.
    prob: dict
    coefficient: dict  # delta/event -> discounted weight
    cost: float
    front: dict  # finest: witnesses; abstract: immediate child edge IDs only
    anchors: set
    validation: dict  # 第二组样本用于风险评估，不作扩张门控
    inferred: bool = False  # contains neighbor-interpolated rather than direct evidence
    support: float = 1.0
    raw: dict | None = None
    raw_validation: dict | None = None

    @property
    def law(self):
        return self.prob if self.raw is None else self.raw

    @property
    def holdout(self):
        return self.validation if self.raw_validation is None else self.raw_validation


@dataclass(frozen=True)
class ChildEdge:
    """Only immediate-child edge identity; never a physical snapshot handle."""

    source: int
    row_id: int  # opaque local lower-row index, no physical action identity
    label: tuple
    duration: int


@dataclass(frozen=True)
class LawRow:
    row_id: int
    prob: dict
    validation: dict
    anchors: frozenset
    inferred: bool = False


@dataclass(frozen=True)
class LawView:
    """The ONLY input to higher-scale dynamics construction.
    No states, simulator, B, witnesses, raw keys or lower-scale values.
    """

    exp: tuple
    points: tuple
    rows: tuple
    root: int

    def __post_init__(self):
        # A law view is a local coordinate contract, not a physical state view.
        # Validate even a manually supplied view, before any abstraction.
        dim = len(exponent(self.exp))
        pts = tuple(integer_vector(k, dim) for k in self.points)
        if not pts or len(set(pts)) != len(pts) or len(self.rows) != len(pts):
            raise ValueError("one selected law per unique local lattice point required")
        if (
            isinstance(self.root, (bool, np.bool_))
            or not isinstance(self.root, Integral)
            or not 0 <= self.root < len(pts)
        ):
            raise ValueError("invalid local root index")
        for r in self.rows:
            if not isinstance(r, LawRow):
                raise TypeError("expected selected local LawRow")
            ids = (r.row_id, *r.anchors)
            if any(
                isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i < 0
                for i in ids
            ):
                raise ValueError(
                    "row and anchor evidence IDs must be opaque nonnegative integers"
                )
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
                # Stopped branches are represented explicitly in rows.
                # This is only a validation, never normalization or mass filling.
                if not math.isclose(sum(law.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError("law mass including stopped events must be one")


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
        self.points = [integer_vector(x, len(self.exp)) for x in point_ids]
        self.point_ix = {k: i for i, k in enumerate(self.points)}
        if not self.points or len(self.points) != len(groups) or len(rows) != len(groups):
            raise ValueError("point, group and row counts must agree")
        if len(self.point_ix) != len(self.points):
            raise ValueError("duplicate lattice point")
        if any(not rs for rs in rows):
            raise ValueError("every modeled point requires a candidate row")
        if (
            isinstance(root_index, (bool, np.bool_))
            or not isinstance(root_index, Integral)
            or not 0 <= root_index < len(self.points)
        ):
            raise ValueError("invalid local root index")
        self.source_exp = None if source_exp is None else exponent(source_exp, len(self.exp))
        self.ix = (
            {k: i for i, g in enumerate(groups) for k in g} if self.source_exp is None else {}
        )
        self.store = {}
        self.root = root_index
        self.bonus = None
        self.lower_selected_rows = ()
        self.n = len(groups)
        self.maxa = max(map(len, rows))
        self._index_rows()

    def _index_rows(self) -> None:
        rows = self.rows
        self.mask = np.zeros((self.n, self.maxa), bool)
        self.D = np.zeros((self.n, self.maxa, self.n))
        self.b = np.zeros((self.n, self.maxa))
        # 图拓扑在一次构造后固定；跨轮改动的是 store 中的价值。
        self._outside = [[] for _ in rows]
        self._dead = [
            all(label == DEAD for row in choices for label, _ in row.prob) for choices in rows
        ]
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
        self.mask[i, a] = True
        self.b[i, a] = -row.cost
        for law in (row.prob, row.validation, row.front):
            for label, _ in law:
                self._validate_label(label, "spatial transition")
        for label, weight in row.coefficient.items():
            self._validate_label(label, "value coefficient")
            target = self.resolve(i, label)
            if target[0] == "known":
                self.D[i, a, target[1]] += weight
            elif target == GOAL:
                self.b[i, a] += weight
            elif target == FAIL:
                self.b[i, a] -= weight
            elif target[0] == "unknown":
                self._outside[i].append((a, target[1], weight))

    def resolve(self, i, lab):
        """Decode only at graph access; known/unknown is NOT part of the law."""
        if lab[0] != "delta":
            return lab
        if event_of(lab) is not None:
            return event_of(lab)
        pt = shift(self.points[i], lab[1])
        return ("known", self.point_ix[pt]) if pt in self.point_ix else ("unknown", pt)

    def law_view(self):
        """Export ONE locally selected law per modeled point, not raw actions.
        The row ID is a route handle only, not a physical control or value.
        """
        chosen = self.plan_select(self.scores())
        out = []
        for i, j in enumerate(chosen):
            r = self.rows[i][int(j)]
            out.append(
                LawRow(int(j), dict(r.law), dict(r.holdout), frozenset(r.anchors), r.inferred)
            )
        return LawView(tuple(self.exp), tuple(self.points), tuple(out), self.root)

    def root_index(self, root):
        return self.root if self.source_exp is not None else self.ix[root]

    def dead(self, i):
        return self._dead[i]

    def read(self, i):
        if self.dead(i):
            return 0.0
        return float(self.store.get(self.points[i], 0.0))

    def assigned(self, i):
        return self.points[i] in self.store

    def values(self):
        return np.array([self.read(i) for i in range(self.n)])

    def scores(self, i=None):
        """Read CURRENT values, never perform a speculative value backup.
        Measured out-of-graph sources with an assigned value remain readable.
        Unassigned destinations, including unobserved/pruned mass, contribute 0.
        """
        v = self.values()
        if i is None:
            return np.stack([self._score_row(j, v) for j in range(self.n)])
        return self._score_row(i, v)

    def best_action(self, index, values):
        scores = self._score_row(index, values)
        action = int(np.argmax(scores))
        return action, float(scores[action])

    def _score_row(self, i, v):
        q = self.D[i] @ v + self.b[i]
        for action, target, weight in self._outside[i]:
            q[action] += weight * self.store.get(target, 0.0)
        return np.where(self.mask[i], q, -np.inf)

    def assign(self, i, new, p):
        """One assignment event; immediate, source-independent, explicit zero is assigned."""
        had = self.assigned(i)
        old = self.read(i)
        if self.dead(i):
            value = 0.0
        elif had:
            value = p * old + (1 - p) * new
        else:
            value = float(new)
        self.store[self.points[i]] = float(value)
        return had, old, float(value)

    def plan_select(self, q):
        """扩散、规律导出、验证共用一套选择规则。价值回归和动作拟合仍使用纯 Q。"""
        return self.select(q if self.bonus is None else q + self.bonus)

    def select(self, q):
        return np.argmax(np.where(self.mask, q, -np.inf), axis=1)

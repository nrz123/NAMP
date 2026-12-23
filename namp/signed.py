"""Optional signed backups on the regional direct engine, for terminal tasks.

Each revision carries (positive, negative, cost, positive from a coarse
anchor in this decision). The fourth channel is a subset of the first.
Keep the scalar projection in the original floating-point summation order.
"""

from collections import Counter

from .graph import FAIL, GOAL, event_of
from .regions import _coarser

EPS = 1e-10
ZERO = (0.0, 0.0, 0.0, 0.0)
MODES = ("scalar", "split", "local", "retry", "evidence")


def weight(mode, p, opposed, count):
    if mode == "local" and opposed:
        return 0.0
    if mode == "evidence":
        return p / (1 + count)
    return p


def check(parts, value):
    a, b, c, t = parts
    if abs(a - b - c - value) > 1e-9 or t > a + 1e-9:
        raise ArithmeticError((parts, value))


class Signed:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.records = {}
        self.support = {}
        self.begin(0)

    def begin(self, revision):
        self.start = revision
        self.counts = Counter()
        self.conflicts = set()
        self.retested = set()

    def read(self, view, k, old):
        if old is None:
            return ZERO
        if not old.revision:
            assert abs(old.value) == 1
            if old.value < 0:
                return (0.0, 1.0, 0.0, 0.0)
            return (1.0, 0.0, 0.0, float(max(view.width) > 1))
        a, b, c, t = self.records[old.revision]
        if old.revision <= self.start:
            t = 0.0
        if _coarser(old.width, view.width):
            grid = view.field.grid
            source = old.box if old.box is not None else grid.box(old.center, old.width)
            dst = grid.box(view.center(k), view.width)
            rho = grid.fraction(source, dst) ** (1 / grid.transfer_dimension)
            return a * rho, b * rho, c * rho, t * rho
        return a, b, c, t

    def parts(self, g, i, row):
        if row.rewards:
            raise ValueError("terminal feedback only")
        a = b = t = 0.0
        c = row.cost
        v = g.regions
        for lab, w in row.coefficient.items():
            event = event_of(lab)
            if event == GOAL:
                a += w
                if max(v.width) > 1:
                    t += w
            elif event == FAIL:
                b += w
            elif event is None and w:
                kind, dst = g.resolve(i, lab)
                if kind == "known":
                    k = g.points[dst]
                    if g.stopped_boundary(dst) is not None and v.anchor(k) is None:
                        b += w
                        continue
                else:
                    k = dst
                x, y, z, u = self.read(v, k, v.lookup(k))
                a += w * x
                b += w * y
                c += w * z
                t += w * u
        return (a, b, c, t)

    def update(self, g, i, row, incoming, var, p):
        v = g.regions
        k = g.points[i]
        if v.anchor(k) is not None:
            return
        old = v.lookup(k)
        if g.dead(i):
            incoming = g.stopped_value if g.stopped_value is not None else 0.0
            var = 0.0
            new = (0.0, -incoming, 0.0, 0.0)
        else:
            new = self.parts(g, i, row)
        check(new, incoming)
        prev = self.read(v, k, old)
        coarse = old is not None and _coarser(old.width, v.width)
        if old is None or (g.dead(i) and (g.filter_self_loops or g.stopped_value is not None)):
            p = 0.0
        region = (v.width, k)
        if self.mode == "evidence" and v.field.moving:
            region = v.field.grid.box(v.center(k), v.width)
        if self.mode == "evidence" and not row.inferred and new[0] + new[1] > EPS:
            # One signature per distinct observed transition law in the cell.
            # Neither a repeated backup nor a change of value is new evidence.
            self.support.setdefault(region, set()).add(frozenset(row.prob.items()))
        count = self.counts
        count["writes"] += 1
        if incoming > EPS:
            count["positive"] += 1
        if coarse:
            count["from_parent"] += 1
            opposed = (old.value < -EPS and incoming > EPS) or (
                old.value > EPS and incoming < -EPS
            )
            if opposed:
                count["opposed"] += 1
                self.conflicts.add(region)
            new_p = weight(self.mode, p, opposed, len(self.support.get(region, ())))
            if new_p != p:
                count["reweighted"] += 1
            p = new_p
        # The original net readout preserves exact ties when the independent
        # channels have an algebraically equal but differently rounded sum.
        value = v.update_region(k, incoming, p, var)
        merged = tuple(p * x + (1 - p) * y for x, y in zip(prev, new, strict=True))
        check(merged, value)
        self.records[v.field.revision] = merged
        if merged[0] > EPS and merged[1] > EPS:
            count["mixed"] += 1
        if incoming > EPS and value <= EPS:
            count["flip"] += 1
            if value + p * prev[1] > EPS:
                count["negative_flip"] += 1
                if coarse:
                    count["parent_flip"] += 1
        if incoming < -EPS and value >= -EPS and value - p * prev[0] < -EPS:
            count["positive_hides_negative"] += 1

    def retry(self, p, g, chosen, order, attempts):
        v = g.regions
        for j in dict.fromkeys([chosen, *order]):
            action = g.rows[g.root][j].action
            h = p.root_predictions[action]
            if p.boundary.event(h) or attempts.get(action, 0):
                continue
            k = p.boundary.point(h)
            if v.anchor(k) is not None or k in self.retested:
                continue
            a, b, _, _ = self.read(v, k, v.lookup(k))
            if (v.width, k) in self.conflicts or min(a, b) > EPS:
                self.retested.add(k)
                self.counts["retried"] += 1
                return action
        return None


def retry(p, g, chosen, order, attempts):
    return p.regions.signed.retry(p, g, chosen, order, attempts)


class SignedPlanning:
    """Attach the channels to one trajectory, including isolated feedback forks."""

    def plan(self, *, alternative_level=None):
        field = self.regions
        if self.signed_mode != "scalar" or self.audit_channels:
            if not hasattr(field, "signed"):
                field.signed = Signed(self.signed_mode)
            field.signed.begin(field.revision)
        return super().plan(alternative_level=alternative_level)

    def _choose_action(self, graph, step, passes, credits):
        d = super()._choose_action(graph, step, passes, credits)
        if self.audit_channels:
            ledger = self.regions.signed
            actions = [*self.actions, d.action]
            parts = [
                ledger.parts(graph, graph.root, self.row_cache[self.plan_root, a])
                for a in actions
            ]
            raw = graph.scores(graph.root)[: len(self.actions)]
            for vec, q in zip(parts[:-1], raw, strict=True):
                check(vec, q)
            self.root_parts = parts
            self.final_score = next(q for action, q in d.candidates if action == d.action)
        return d

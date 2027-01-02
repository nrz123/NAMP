"""Coarse conditional-value targets and selective verification of feedback routes."""

from time import process_time

from .advance_review import PairedGraph
from .distant_review import corrections
from .group_values import Pair
from .guarded_review import PaceReview, RollingBudget
from .horizon import pressure


def conditional_pair(probabilities, duration, decay):
    """Two mutually exclusive terminal outcomes, plus a bounded passage penalty."""
    goal, collision, cross = probabilities
    if not (
        0 <= goal <= 1
        and 0 <= collision <= 1
        and goal + collision <= 1 + 1e-10
        and 0 <= cross <= 1
        and duration > 0
    ):
        raise ValueError("invalid route forecast")
    discount = decay**duration
    gain = 0.8 * goal
    loss = 0.8 * collision + 0.2 * (1 - cross)
    return Pair(
        -discount * loss,
        discount * gain,
        discount**2 * max(0, gain + loss - (gain - loss) ** 2),
    )


class RouteGraph(PairedGraph):
    targets = None

    def blend_route(self, i, item):
        if not self.targets or i not in self.targets:
            return item
        target, log = self.targets[i]
        # Exactly once per backed layer, before updating the signed regional store.
        merged = target.fuse(item, 0.5)
        log.append([float(item.value), float(merged.value)])
        return merged


class RouteReview(PaceReview):
    coarse_model_type = RouteGraph

    def screen(self, p):
        self.cached_paths = {}
        return super().screen(p)

    def route_inputs(self, p, i, offset):
        t = self.samples_bank[i]
        if i not in self.cached_paths:
            sim = p.boundary
            h = p.plan_root
            path = [sim.state(h)]
            for u in t.path:
                h = self.targets[h, u]
                path.append(sim.state(h))
            if t.failed and h != t.handle:
                path.append(sim.state(t.handle))
            self.cached_paths[i] = path
        path = self.cached_paths[i]
        if len(path) <= offset + 1:
            return None
        values = p.route_forecast(
            p.guidance,
            path[offset],
            path[offset + 1 :],
            self.left - offset,
            -1 if t.failed else int(t.hit),
        )
        return values, len(path) - 1 - offset

    def partition_model(self, p, lower, exp):
        graph = super().partition_model(p, lower, exp)
        graph.targets = {}
        if not self.pending or not self.extend_bank:
            return graph
        log = p.audit["route"] = dict(prefix=[], root=[])
        for i, n, _, cell in self.prefixes:
            if i not in p.audit["access"][-1]:
                continue
            j = graph.point_ix[p.window.project(cell, exp)]
            result = self.route_inputs(p, i, n)
            if (
                result is None
                or graph.dead(j)
                or graph.regions.anchor(graph.points[j]) is not None
            ):
                continue
            prob, duration = result
            target = conditional_pair(prob, duration, p.layer_decay)
            changes = []
            graph.targets[j] = (target, changes)
            log["prefix"].append(
                [i, n, duration, *prob, target.negative, target.positive, changes]
            )
        return graph

    def route_scores(self, p, rows, scores):
        if not self.narrow or "route" not in p.audit:
            return scores
        adjusted = []
        for r, v in zip(rows, scores, strict=True):
            i = r[0]
            probs, duration = self.route_inputs(p, i, 0)
            goal, post, cross = probs
            bonus = 0.18 * (goal - post) + 0.05 * (cross - 1)
            p.audit["route"]["root"].append([i, duration, *probs, bonus])
            adjusted.append(v + bonus)
        return adjusted


class SelectiveBudget(RollingBudget):
    """Use physical screening at narrow passages, and skip irrelevant stress tests."""

    reuse = True

    @staticmethod
    def keep_gap(section, prior, left):
        if prior.steps >= left - 1:
            return 0.33 if section else 0.18
        return 0.265 if section else 0.18

    def probe(self, paths, evaluate, info, left, side):
        best = max(paths, key=lambda r: r.score)
        super().probe(paths, evaluate, info, left, side)
        if info["early"]["checks"] or info["keep"] or left < 4:
            return
        if best.event == 1 and best.gap >= 0.15:
            return
        if self.room < 50 * left or (
            self.deadline is not None and self.deadline - process_time() < 0.045
        ):
            return
        start = len(paths)
        before = info["calls"]
        evaluate(corrections(best, left, side))
        info["rescue"] = [
            len(paths) - start,
            info["calls"] - before,
            sum(r.event == 1 for r in paths[start:]),
        ]

    def compare(self, env, g, paths, current, hits, left, info, **kwargs):
        best = hits[0]
        if info["keep"] or left < 3 or best.steps <= 1:
            return best
        late = best.steps == left
        if not late and best.gap >= 0.22:
            return best
        rival = next((x for x in hits if x.first != best.first and x.steps > 1), None)
        # Each candidate can gain at most .10 on each of the two branches.
        if rival is None or best.score - rival.score > 0.20 + 1e-12:
            info["skip_pressure"] = "solo" if rival is None else "bound"
            return best
        pair = [best, rival]
        j, log = pressure(env, g, pair, late and best.gap >= 0.22, left, **kwargs)
        info["pressure"] = log
        info["calls"] += log["calls"]
        return pair[j]


class RiskReview(RouteReview):
    allocation_type = SelectiveBudget

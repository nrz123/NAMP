"""Closed-loop continuation and explicit switching tests for measured trajectories."""

from dataclasses import dataclass
from math import tanh

from .continuity import RoutePassage, remember
from .graph import GOAL, event_of


@dataclass(frozen=True)
class Feedback:
    remaining: int
    side: int = 0
    turning: int = 0

    def __post_init__(self):
        if self.remaining < 1 or not 0 <= self.turning <= self.remaining:
            raise ValueError("invalid feedback horizon")
        if self.side not in (-1, 0, 1) or bool(self.side) != bool(self.turning):
            raise ValueError("invalid turn")

    def tolist(self):
        # The episode encoder uses tolist() for structured verification fields.
        return [self.remaining, self.side, self.turning]

    def action(self, guidance, state, index=0):
        if not 0 <= index < self.remaining:
            raise IndexError("feedback horizon exhausted")
        side = self.side if index < self.turning else 0
        return guidance.control(state, self.remaining - index, side)

    def advance(self):
        if self.remaining == 1:
            return None
        turn = max(0, self.turning - 1)
        return Feedback(self.remaining - 1, self.side if turn else 0, turn)


def commit(planner, decision, event):
    """Only an executed, matched, nonterminal action can advance a policy."""
    remember(planner, decision, event)
    planner.feedback = None
    if planner.suffix:
        policy = decision.verification["continuation"].get("policy")
        if policy is not None:
            planner.feedback = policy.advance()
            planner.metrics["feedback_saved"] += 1
            # Keep the prior next action for diagnostics only, never old sim states.
            planner.metrics["turn_saved"] += int(bool(planner.feedback.turning))


def switch_reason(current, candidate, guidance):
    """Require a material benefit and reject a large regression on the other axis."""
    saved = len(current.path) - len(candidate.path)
    safer = candidate.clearance - current.clearance
    arrival = guidance.margin(candidate.state) - guidance.margin(current.state)
    if arrival >= -0.10:
        if safer >= 0.10 and saved >= -1:
            return "safer"
        if saved >= 2 and safer >= -0.02:
            return "faster"
    return None


class FeedbackPassage(RoutePassage):
    """Generate a new physical witness before limiting work on any coarse level."""

    def __init__(self):
        super().__init__()
        self.fresh = []
        self.support = {}
        self.lateral = None

    def proposals(self, p):
        x = p.boundary.state(p.plan_root)
        left = min(p.c.depth, p.boundary.env.limit - p.boundary.env.steps)
        if p.feedback and p.feedback.remaining <= left:
            a = p.feedback.action(p.guidance, x)
            self.fresh.append(a)
            p.metrics["feedback_attempts"] += 1
            p.metrics["corrected"] += int(bool(p.suffix) and a != p.suffix[0])
        super().proposals(p)
        if self.bends:
            self.lateral = p.guidance.lateral_axis(x)

    def previous(self, p):
        if p.feedback:
            return tuple(self.fresh)
        return super().previous(p)

    def replay_length(self, p):
        return p.feedback.remaining if p.feedback else super().replay_length(p)

    def replay_control(self, p, handle, index):
        if not p.feedback:
            return super().replay_control(p, handle, index)
        a = p.feedback.action(p.guidance, p.boundary.state(handle), index)
        self.fresh.append(a)
        return a

    def check_prefix(self, p):
        valid = super().check_prefix(p)
        if p.feedback:
            if valid:
                p.metrics["feedback_valid"] += 1
            else:
                # Never pass a truncated feedback attempt to the fixed-path review.
                self.fresh.clear()
        return valid

    def exploring(self, p, point, exp):
        return (
            self.lateral is not None
            and not self.confirmed
            and point == p.window.project(p.boundary.point(p.plan_root), exp)
        )

    def prioritize_faces(self, p, point, exp, order):
        if not self.exploring(p, point, exp):
            return order
        axis, _ = self.lateral
        # Preserve the number of initial face tests and all per-face draws.
        return sorted(order, key=lambda face: face[0] != axis)

    def sample_faces(self, p, point, exp, faces):
        rows = super().sample_faces(p, point, exp, faces)
        if self.exploring(p, point, exp):
            axis, orientation = self.lateral
            tested = {sign for i, sign, *_ in self.checked if i == axis}
            if tested == {-1, 1}:
                # Prefer directions with a non-failing exit. An untested face
                # never counts as a negative observation. Each scale votes once.
                live = {-1: 0.0, 1: 0.0}
                for row in rows:
                    _, i, sign, *_ = row.action
                    if i == axis:
                        live[sign * orientation] = sum(
                            weight
                            for (edge, _), weight in row.prob.items()
                            if event_of(edge) is None or event_of(edge) == GOAL
                        )
                self.support[tuple(exp)] = live[1] - live[-1]
                p.metrics["paired_scales"] += 1
                p.metrics["directional_scales"] += int(live[1] != live[-1])
        return rows

    def rank_hits(self, p, hits, score):
        return max(hits, key=score)

    def select_hit(self, p, hits, q, report):
        bias = sum(self.support.values()) / max(1, len(self.support))
        old = next((t for t in hits if t.source == "suffix"), None)

        def score(t):
            margin = p.guidance.margin(t.state)
            return (
                p.layer_decay ** len(t.path) * (0.8 + 0.2 * margin)
                + 0.30 * t.clearance
                + 0.06 * t.side * bias
                + min(0.05, p.review_weight) * tanh(q(t.index))
            )

        best = self.rank_hits(p, hits, score)
        if old is not None:
            p.metrics["verified_choices"] += 1
            if best is not old:
                reason = switch_reason(old, best, p.guidance)
                if reason is None:
                    p.metrics["blocked_switch"] += 1
                    best = old
                else:
                    p.metrics[reason] += 1
        if best.source == "suffix":
            policy = p.feedback
        elif best.source == "chain":
            policy = None
        else:
            turning = (best.horizon + 3) // 4 if best.side else 0
            policy = Feedback(best.horizon, best.side, turning)
        if best.side and bias:
            p.metrics["aligned_turn"] += int(best.side * bias > 0)
            p.metrics["opposed_turn"] += int(best.side * bias < 0)
        report["policy"] = policy
        report["clearance"] = best.clearance
        report["direction_bias"] = bias
        return best

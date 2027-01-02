"""Refine one ambiguous interface with a strictly bounded extra sample budget."""

from math import prod
from random import Random

from .fixed_grid import JointField, JointView, draw_face
from .focused import FocusedFaces, desire, viable
from .graph import GOAL
from .interface import LIVE, face_row
from .passage import PassageUpdates
from .shared_faces import SampledPassage


class PhysicalView(JointView):
    def _anchor_value(self, point):
        value = super()._anchor_value(point)
        if (
            value == 1
            and max(self.width) == 1
            and not self.field.whole_goal(*self.bounds(point))
        ):
            # An individual terminal successor is labeled by the simulator,
            # even if its cell also contains nonterminal states.
            return None
        return value


class PhysicalField(JointField):
    view_type = PhysicalView

    def __init__(self, *args, whole_goal, **kwargs):
        self.whole_goal = whole_goal
        super().__init__(*args, **kwargs)


class SingleWeightFaces(FocusedFaces):
    # The transition row already assigns n/m to the target in both Q and
    # propagation. Keep the dimension preference without a second n/m prior.
    connectivity_prior = False


class RemainingControls(PassageUpdates):
    def face_controls(self, planner):
        return planner.extra_actions


def augment(window, point, exp, axis, sign, original):
    """Draw up to two new fine cells on A's side, excluding existing votes."""
    ranges = window.intervals(point, exp)
    edge = ranges[axis][int(sign > 0)]
    ranges[axis] = (edge, edge)
    count = prod(hi - lo + 1 for lo, hi in ranges)
    if count <= len(original):
        return ()
    rng = Random(repr((window.seed, tuple(map(int, point)), tuple(map(int, exp)), axis, sign)))
    draws = draw_face(ranges, min(count, len(original) + 2), rng)
    return tuple(c for c in draws if c not in original)[:2]


class AdaptivePassage(SampledPassage):
    coarse_model_type = SingleWeightFaces

    def __init__(self):
        super().__init__()
        self.other = RemainingControls()
        self.spent = 0
        self.checked = []

    def allowance(self, planner):
        horizon = min(
            planner.review_horizon,
            planner.c.depth,
            planner.boundary.env.limit - planner.boundary.env.steps,
        )
        return super().allowance(planner) - max(0, horizon - 1) * (len(planner.actions) + 1)

    def ballots(self, planner, exp, faces):
        faces = list(faces)
        for face, entry in zip(faces, super().ballots(planner, exp, faces), strict=True):
            self.checked.append((*face, entry[-1]))
            yield entry

    def initial_faces(self, planner, point, exp, faces):
        return super().sample_faces(planner, point, exp, faces)

    def sample_faces(self, planner, point, exp, faces):
        self.checked = []
        rows = self.initial_faces(planner, point, exp, faces)
        if self.spent >= planner.refinement_cap:
            return rows
        # Resolve a split vote before spending on apparent dead ends. If a
        # node has no usable exit, try the omitted controls on a preferred face.
        blocked = not viable(rows)
        best = None
        for axis, sign, dest, draws, votes in self.checked:
            if None not in votes or GOAL in votes:
                continue
            shift = sign * self.drift[axis] if self.drift is not None else 0
            split = LIVE in votes
            if not (split or blocked or shift > 0):
                continue
            if not any(self.probes[c] is not None for c in draws):
                continue
            rank = (split, desire(exp, planner.grid_rules.preference, axis) * (1 + 0.9 * shift))
            if best is None or rank > best[0]:
                best = (rank, axis, sign, dest, draws, votes)
        if best is None:
            return rows
        _, axis, sign, dest, draws, votes = best
        extra = (
            () if LIVE not in votes else augment(planner.window, point, exp, axis, sign, draws)
        )
        missing = [
            c
            for c, v in zip(draws, votes, strict=True)
            if v is None and self.probes[c] is not None
        ]
        if not missing and not extra:
            return rows
        # Preflight a whole refinement. No partial result when budget is low.
        budget = min(planner.refinement_cap - self.spent, self.allowance(planner))

        def cost(new):
            return len(planner.probe_actions) * sum(c not in self.probes for c in new) + len(
                planner.extra_actions
            ) * sum(c not in self.other.probes for c in (*missing, *new))

        if cost(extra) > budget:
            extra = ()
        if cost(extra) > budget or not (extra or missing):
            return rows
        stats = planner.metrics
        before = stats["face_calls"]
        old_hits = len(votes) - votes.count(None)
        combined = dict(zip(draws, votes, strict=True))
        if extra:
            more = next(super().ballots(planner, exp, [(axis, sign, dest, extra)]))[-1]
            combined.update(zip(extra, more, strict=True))
            missing.extend(
                c for c in extra if combined[c] is None and self.probes[c] is not None
            )
        # Other all-zero faces may share every control trajectory just
        # requested. Recheck them together, with no additional physical calls.
        if missing:
            batch = [(axis, sign, dest, missing)]
            covered = set(missing)
            for i, direction, neighbor, cells, first in self.checked:
                if neighbor == dest or any(first):
                    continue
                if all(c in covered or c in self.other.probes for c in cells):
                    batch.append((i, direction, neighbor, cells))
            results = self.other.ballots(planner, exp, batch)
            recovered = next(results)[-1]
            combined.update(zip(missing, recovered, strict=True))
            stats["rescued_votes"] += sum(v is not None for v in recovered)
            for i, direction, neighbor, labels in results:
                row = face_row(point, neighbor, i, direction, labels, planner.layer_decay)
                if row is not None:
                    stats["rescued_votes"] += row.action[3]
                    stats["interface_hits"] += row.action[3]
                    stats["connected_faces"] += 1
                    stats["recovered_faces"] += 1
                    rows.append(row)
        used = stats["face_calls"] - before
        self.spent += used
        stats["refinement_calls"] += used
        stats["refined_faces"] += 1
        stats["interface_draws"] += len(extra)
        replacement = face_row(
            point, dest, axis, sign, list(combined.values()), planner.layer_decay
        )
        if replacement is not None:
            stats["interface_hits"] += replacement.action[3] - old_hits
            if not old_hits:
                stats["connected_faces"] += 1
                stats["recovered_faces"] += 1
            rows = [r for r in rows if r.action[1:3] != (axis, sign)]
            rows.append(replacement)
        rows.sort(key=lambda r: r.action[1:3])
        return rows

"""Use paid-in-full control segments to extend the first coarse frontier."""

from math import hypot
from time import process_time

from .advance_review import as_program
from .graph import move
from .interface import action_row
from .rolling_recovery import Program
from .successor_review import SuccessorReview


def alert(best, left):
    if best.event != 1:
        return "empty"
    if best.steps == left:
        return "deadline"
    if best.gap < 0.22:
        return "gap"
    return "clear"


def corrections(best, left, side):
    # A short turn plus countersteer. A faster rival is scored on its own rollout.
    f = (
        as_program(best.policy)
        if isinstance(best.policy, Program) or hasattr(best.policy, "reverse")
        else Program((0.0,) * left, min(2, left - 1))
    )
    width = max(1, left // 5)
    for turn, delta in ((0.0, 1), (-0.85, 1), (0.85, 1), (-0.55, 0), (0.55, 0), (side, 1)):

        def adjust(t, x):
            shift = turn if t < width else -0.65 * turn if t < 2 * width else 0.0
            return max(-2.0, min(2.0, x + shift))

        yield Program(
            tuple(adjust(i, x) for i, x in enumerate(f.lateral[:-1])) + (0.0,),
            min(left - 1, f.lead + delta),
        )


class Allocation:
    def __init__(self, advance, room, deadline=None):
        self.advance = advance
        self.room = room
        self.deadline = deadline

    @staticmethod
    def keep_gap(section, prior, left):
        # Only relax continuation when a validated route has time in reserve.
        if prior.steps < left:
            return 0.26 if section else 0.22
        return 0.33 if section else 0.18

    def probe(self, paths, evaluate, info, left, side):
        best = max(paths, key=lambda r: r.score)
        reason = alert(best, left)
        log = info["early"] = dict(
            reason=reason, checks=0, calls=0, before=len(paths), new_hits=0
        )
        if not self.advance or reason == "clear" or left < 3:
            return
        # Reserve the original stress batch and one control. No increase to the hard cap.
        if self.room < 50 * left or (
            self.deadline is not None and self.deadline - process_time() < 0.045
        ):
            log["skip"] = True
            return
        calls = info["calls"]
        evaluate(corrections(best, left, side))
        added = paths[log["before"] :]
        if added:
            info["keep"] = False
        log.update(
            checks=len(added),
            calls=info["calls"] - calls,
            new_hits=sum(int(r.event == 1) for r in added),
        )


class LeanReview(SuccessorReview):
    long = False
    early_warning = False

    def after_observation(self, p):
        env = p.boundary.env
        self.allocation = Allocation(
            self.early_warning, p.remaining_calls(env), self.stop if self.tight_cpu else None
        )
        return super().after_observation(p)

    def screen(self, p):
        d = super().screen(p)
        if d is not None:
            return d
        self.bounded = bool(p.metrics["full"] and not self.narrow)
        if self.bounded:
            # When the local forecast failed, retain the joint search and bound
            # its width; the rise in demand must not consume the next control.
            self.limits = self.original = self.final = (
                (1, 1, 2) if self.tight_cpu else (1, 2, 3)
            )
            self.last_pass = p.c.value_iterations
            p.audit["short"] = True
            p.audit["replan_limits"] = self.limits
        self.extend_bank = (
            self.long
            and self.narrow
            and (not self.tight_cpu or self.stop - process_time() > 0.105)
        )
        if self.narrow:
            p.audit["corridor"] = dict(enabled=self.extend_bank, paths=[], tight=self.tight_cpu)
        return None

    def begin(self):
        super().begin()
        if self.narrow:
            if self.pending:
                self.limits = (1, 0 if self.tight_cpu else 1, 8 if self.extend_bank else 2)
            else:
                # The root still uses all seven innovations on each joint sweep.
                self.limits = (1, 0, 1)

    def expand(self, p, weight, *, fine):
        if (
            self.tight_cpu
            and self.stop - process_time() < 0.060
            and (fine or getattr(self, "admitted", 0) > 0)
        ):
            return False
        return super().expand(p, weight, fine=fine)

    def propose_after_backup(self, p):
        if self.pending and self.tight_cpu and self.stop - process_time() < 0.070:
            self.pending = False
            self.log["mode"] = "cpu"
            return
        super().propose_after_backup(p)


class SpanReview(LeanReview):
    long = True

    def root_rows(self, p, point, exp):
        rows = super().root_rows(p, point, exp)
        self.corridor_paths = {}
        self.corridor_links = {}
        self.corridor_cells = set()
        if not (self.pending and self.extend_bank):
            return rows
        self.corridor_cells.add(point)
        for r in rows:
            if r.action[0] == "prefix":
                k = r.action[1]
                _, n, _, cell = next(z for z in self.prefixes if z[0] == k)
                dest = p.window.project(cell, exp)
                self.corridor_cells.add(dest)
                self.corridor_paths[dest] = (k, n, 0)
        return rows

    def admission_order(self, p, graph, masses):
        ranked = super().admission_order(p, graph, masses)
        if not (self.pending and self.extend_bank):
            return ranked
        if graph.n == 1:
            return ranked[:2]
        return [
            (key, mass) for key, mass in ranked if key in self.corridor_links and mass >= 0.05
        ]

    def continuation(self, p, point, exp):
        k, start, depth = self.corridor_paths[point]
        if depth >= (1 if self.tight_cpu else 3):
            return
        sim = p.boundary
        h = p.plan_root
        view = p.regions.view(exp)
        for t, u in enumerate(self.samples_bank[k].path, 1):
            h = self.targets[h, u]
            if t == start:
                x = sim.state(h)
            if t < start + 2:
                continue
            if sim.event(h):
                break
            y = sim.state(h)
            length = hypot(y[0] - x[0], y[1] - x[1])
            if length < 0.18:
                continue
            dest = p.window.project(sim.point(h), exp)
            if dest in self.corridor_cells or view.anchor(dest) is not None:
                continue
            self.corridor_cells.add(dest)
            self.corridor_paths[dest] = (k, t, depth + 1)
            self.corridor_links[dest] = (k, start, t, length)
            return action_row(
                ("continue", k, t - start), {(move(point, dest), t - start): 1.0}, p.layer_decay
            )

    def admitted_rows(self, p, graph, edges, point, exp):
        if self.pending and self.extend_bank and point in self.corridor_paths:
            row = self.continuation(p, point, exp)
            if row:
                # Internal vertices keep the measured feedback segment. Root
                # and frontier cells retain the original face sampling.
                self.admitted += 1
                self.local_left -= 1
                return [row]
        return super().admitted_rows(p, graph, edges, point, exp)

    def partition_model(self, p, lower, exp):
        graph = super().partition_model(p, lower, exp)
        if self.pending and self.extend_bank:
            log = p.audit["corridor"]
            log["paths"] = [
                [k, a, b, round(float(length), 8)]
                for dest, (k, a, b, length) in self.corridor_links.items()
                if dest in graph.point_ix
            ]
            log["size"] = graph.n
        return graph


class DistantReview(SpanReview):
    early_warning = True

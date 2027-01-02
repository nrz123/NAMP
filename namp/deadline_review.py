"""Evaluate time slack under matched disturbances after the last joint backup."""

from dataclasses import replace
from time import process_time

import numpy as np

from .advance_review import AdvanceReview
from .horizon import roll


def shortlist(rows, scores, winner, actions, extra):
    """Compare the new proposal to a verified incumbent whenever both qualify."""
    eligible = [i for i in range(len(rows)) if actions[i] != actions[winner]]
    if not eligible:
        return []
    rival = max(eligible, key=lambda i: (rows[i][0] == extra, scores[i]))
    if scores[winner] - scores[rival] > 0.16:
        return []
    return [winner, rival]


def utility(event, slack, gap):
    if event <= 0:
        return -0.06 if event < 0 else 0.0
    return 0.16 + 0.02 * min(2, slack) + 0.03 * min(1.0, gap / 0.3)


def adjustment(trials):
    """Two deterministic stress tests. Their average is not a calibrated probability."""
    return sum(utility(*t) for t in trials) / len(trials)


class BudgetReview(AdvanceReview):
    """Spend conditional fine rows on verified hits and measured prefixes."""

    def screen(self, p):
        env = p.boundary.env
        self.stop = process_time() + env.cpu_budget - (0.0 if env.steps else p.start_cost)
        self.tight_cpu = env.cpu_budget <= 0.25
        return super().screen(p)

    def representatives(self, p, source):
        rows = super().representatives(p, source)
        if self.narrow and source == p.plan_root:
            kept = {self.samples_bank[i].path[0] for i, *_ in self.prefixes}
            kept.update(t.path[0] for t in self.samples_bank if t.hit and not t.failed)
            rows = [r for r in rows if not any(r.action) or r.action in kept]
        return rows

    def begin(self):
        super().begin()
        if self.narrow and self.tight_cpu and not self.pending:
            # Retain exact root transitions and the joint coarse-to-fine sweep.
            # Do not open more nonroot fine nodes in the last two passes.
            self.limits = (1, 0, 1)


class DeadlineReview(BudgetReview):
    def choose_ready(self, p, graph, step, passes, credits):
        decision = super().choose_ready(p, graph, step, passes, credits)
        if decision is None or not self.narrow:
            return decision
        env = p.boundary.env
        left = env.limit - step
        q = p.audit["ready"]
        winner = q["choice"]
        rows = q["rows"]
        stats = p.audit["stress_pair"] = dict(initial=winner, chosen=winner, calls=0, tests=[])
        controls, scores = zip(*decision.candidates, strict=True)
        pair = shortlist(rows, scores, winner, controls, self.log.get("index"))
        if not pair:
            stats["reason"] = "unopposed"
            return decision
        programs = [self.samples_bank[rows[k][0]] for k in pair]
        if all(t.gap >= 0.32 and len(t.path) <= left - 3 for t in programs):
            stats["reason"] = "margin"
            return decision
        if p.remaining_calls(env) < 4 * left + 2:
            stats["reason"] = "calls"
            return decision
        if self.tight_cpu and self.stop - process_time() < 0.025:
            stats["reason"] = "cpu"
            return decision

        def charge(n):
            p.metrics["batch_launches"] += 1
            for key in ("oracle_samples", "batch_queries", "repair_calls"):
                p.metrics[key] += n

        winds = p.guidance.stresses(env.s, left)
        before = env.calls
        paths, calls = roll(
            env,
            p.guidance,
            [env.s] * 4,
            [t.policy for t in programs for _ in range(2)],
            np.tile(winds, (2, 1, 1)),
            contains=p.window.contains,
            charge=charge,
        )
        assert calls == env.calls - before
        adjusted = list(scores)
        for j, k in enumerate(pair):
            evidence = [
                [r.event, left - r.steps, float(r.gap)] for r in paths[2 * j : 2 * j + 2]
            ]
            adjusted[k] += adjustment(evidence)
            stats["tests"].append([k, evidence])
        selected = max(pair, key=adjusted.__getitem__)
        stats.update(reason="tested", chosen=selected, calls=calls)
        t = self.samples_bank[rows[selected][0]]
        screen = dict(
            decision.verification["screen"], policy=t.policy, gap=t.gap, depth=len(t.path)
        )
        return replace(
            decision,
            action=t.path[0],
            candidates=[(controls[i], adjusted[i]) for i in pair],
            verification=dict(decision.verification, screen=screen),
        )


class GeometricDeadline(DeadlineReview):
    guided = False

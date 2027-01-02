"""One-step recourse on a two-scenario tree after complete joint value backup."""

from dataclasses import replace
from time import process_time

import numpy as np

from .deadline_review import BudgetReview, shortlist, utility
from .horizon import continuations, roll


def eligible(gap, slack):
    return gap < 0.24 or slack <= 1


def value(trial, substitutes):
    own = utility(*trial)
    return max([own] + [utility(*other) - 0.01 for other in substitutes])


def returns(rows):
    return [sum(value(own, others) for own, others in rows[i : i + 2]) / 2 for i in (0, 2)]


def evidence(path, left, initial_gap):
    return [path.event, left - path.steps, float(min(initial_gap, path.gap))]


def recourse(g, successor, left, rival):
    # The displaced rival is only a continuation, never an independent root.
    local = next(continuations(g, successor, left, None))
    return list(dict.fromkeys((rival, local)))


class SuccessorReview(BudgetReview):
    switch = True

    def choose_ready(self, p, graph, step, passes, credits):
        saved = super().choose_ready(p, graph, step, passes, credits)
        if saved is None or not self.narrow:
            return saved
        env, g = p.boundary.env, p.guidance
        left = env.limit - step
        q = p.audit["ready"]
        winner = q["choice"]
        log = p.audit["successor"] = dict(
            initial=winner, chosen=winner, calls=0, extra=0, branches=[], mode="unopposed"
        )
        controls, scores = zip(*saved.candidates, strict=True)
        pair = shortlist(q["rows"], scores, winner, controls, self.log.get("index"))
        if not pair:
            return saved
        options = [self.samples_bank[q["rows"][i][0]] for i in pair]
        if not eligible(options[0].gap, left - len(options[0].path)):
            log["mode"] = "margin"
            return saved

        # Both signed paths reuse each option's already metered first transition.
        def allowed(n):
            if p.remaining_calls(env) < n + 2:
                return "calls"
            if self.tight_cpu and self.stop - process_time() < 0.030:
                return "cpu"
            return None

        reason = allowed(4 * (left - 1))
        if reason:
            log["mode"] = reason
            return saved

        def charge(n):
            p.metrics["batch_launches"] += 1
            for key in ("oracle_samples", "batch_queries", "repair_calls"):
                p.metrics[key] += n

        shocks = g.stresses(env.s, left)
        heads = [p.boundary.state(p.root_predictions[controls[i]]).copy() for i in pair]
        starts = np.repeat(heads, 2, axis=0)
        g.kick(starts, np.tile(shocks[:, 0], (2, 1)))
        if any(env.event(x) or not p.window.contains(env.feat(x)) for x in starts):
            log["mode"] = "terminal"
            return saved
        tails = [t.policy.advance() for t in options]
        seeds = [t for t in tails for _ in range(2)]
        winds = np.tile(shocks[:, 1:], (2, 1, 1))
        before = env.calls
        primary, calls = roll(
            env, g, starts, seeds, winds, contains=p.window.contains, charge=charge
        )
        record = [
            [evidence(x, left - 1, g.clearance(start)), []]
            for x, start in zip(primary, starts, strict=True)
        ]
        log.update(mode="tested", pair=pair, calls=calls, branches=record, backup="held")
        base = returns(record)
        log["held"] = max(range(2), key=lambda j: scores[pair[j]] + base[j])
        if self.switch:
            failed = [i for i, x in enumerate(primary) if x.event <= 0]
            # Upper bound on the utility recovery for each candidate. Suppress
            # optional work only when it cannot change the comparison.
            upper = [
                base[j]
                + sum((0.22 - utility(*record[i][0])) / 2 for i in failed if i // 2 == j)
                for j in range(2)
            ]
            old = log["held"]
            alt = 1 - old
            if (
                not failed
                or scores[pair[alt]] + upper[alt] < scores[pair[old]] + base[old] - 1e-12
            ):
                log["backup"] = "settled"
            else:
                ids = []
                plans = []
                for i in failed:
                    for f in recourse(g, starts[i], left - 1, tails[1 - i // 2]):
                        if seeds[i] != f:
                            ids.append(i)
                            plans.append(f)
                reason = allowed((left - 1) * len(plans))
                if reason:
                    # An incomplete comparison must not displace a verified control.
                    log["backup"] = reason
                    return saved
                if plans:
                    outcomes, n = roll(
                        env,
                        g,
                        starts[ids],
                        plans,
                        winds[ids],
                        contains=p.window.contains,
                        charge=charge,
                    )
                    for i, x in zip(ids, outcomes, strict=True):
                        record[i][1].append(evidence(x, left - 1, g.clearance(starts[i])))
                    log["extra"] = n
                log["backup"] = "compared"
        assert env.calls - before == log["calls"] + log["extra"]
        bonus = returns(record)
        adjusted = [scores[i] + bonus[j] for j, i in enumerate(pair)]
        chosen = int(adjusted[1] > adjusted[0])
        idx = pair[chosen]
        log.update(chosen=idx, bonus=bonus)
        option = options[chosen]
        screen = dict(
            saved.verification["screen"],
            policy=option.policy,
            gap=option.gap,
            depth=len(option.path),
        )
        return replace(
            saved,
            action=controls[idx],
            candidates=[(controls[i], s) for i, s in zip(pair, adjusted, strict=True)],
            verification=dict(saved.verification, screen=screen),
        )


class HeldReview(SuccessorReview):
    switch = False

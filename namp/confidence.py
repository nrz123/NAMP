"""R244. Validate feedback persistence and compare ambiguous roots on paired draws."""

from math import sqrt

import numpy as np

from .distant_routes import stress, stress_samples
from .timed_review import TimedReview, exposure


def pair_stats(differences):
    """The two signs share one noise draw. Only pair means enter the standard error."""
    x = np.asarray(differences, dtype=float).reshape(-1, 4)
    pairs = ((x[:, :2] + x[:, 2:]) * 0.5).ravel()
    return float(pairs.mean()), float(pairs.std(ddof=1) / sqrt(len(pairs)))


def duel(scores, first, old, new, roots, choice):
    """Compare two distinct immediate actions. Preserve an existing suffix veto."""
    different = [i for i in range(1, len(roots)) if roots[i] != roots[0]]
    if not different:
        return None
    if choice:
        return (0, choice, "wind") if choice in different else None
    if first == new and old in different:
        return old, 0, "rank"
    j = different[0]
    if abs(scores[0] - scores[j]) <= 0.015:
        return 0, j, "near"
    return None


def local_order(scores):
    ranked = sorted(scores, key=scores.get, reverse=True)
    if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] <= 0.06:
        return ranked[:2]
    return ranked[:1]


def local_winner(indices, scores, wins, safe, n):
    """Allow a challenger only from the same nominally feasible pool."""
    viable = [i for i in range(len(indices)) if 2 * wins[i] >= n and 4 * safe[i] >= n]
    if not viable:
        return None
    j = max(viable, key=lambda i: scores[indices[i]] + (0.18 * wins[i] + 0.12 * safe[i]) / n)
    return indices[j]


class ConfidenceReview(TimedReview):
    check_near = True

    def choose_local(self, p, trials, scores, log):
        indices = local_order(scores)
        options = [(trials[j], trials[j].policy) for j in indices]
        env = p.boundary.env
        left = env.limit - env.steps
        wins = np.zeros(len(indices), dtype=int)
        safe = np.zeros_like(wins)
        proof = log["probe"] = dict(indices=indices, samples=[], calls=0)
        for k in range(2):
            wind = p.guidance.impulses(env.s, p.expected, left, k)
            batch = stress_samples(p, options, wind, "screen_calls")
            if batch is None:
                break
            outcome, gap, calls = batch
            proof["calls"] += calls
            log["calls"] += calls
            proof["samples"].append([outcome.tolist(), gap.tolist()])
            wins += (outcome == 1).sum(axis=1)
            safe += ((outcome == 1) & (gap >= p.thresholds.gap)).sum(axis=1)
            if np.all(safe == 2) and k == 0:
                break
        n = len(proof["samples"]) * 2
        if not n:
            return None
        return local_winner(indices, scores, wins, safe, n)

    def rank_hits(self, p, hits, score):
        first = "timing" not in p.audit
        best = super().rank_hits(p, hits, score)
        if first:
            self.pool = {id(t): i for i, t in enumerate(hits)}
        return best

    def wind_check(self, p, options):
        initial = []
        w = stress(p, options, capture=initial)
        if not w:
            return None
        timing = p.audit["timing"]
        env = p.boundary.env
        left = env.limit - env.steps
        ids = [self.pool[id(t)] for t, f in options]
        scores = [v - exposure(g, m, s, left) for v, g, m, s in timing["rows"]]
        old = ids.index(timing["old"]) if timing["old"] in ids else -1
        check = duel(
            [scores[i] for i in ids], ids[0], old, timing["new"], w["roots"], w["choice"]
        )
        w["indices"] = ids
        if check is None or (not self.check_near and check[2] == "near"):
            return w
        a, b, reason = check
        outcome, gap, _ = initial[0]
        utility = outcome + 0.25 * np.clip(gap, 0, 1)
        diff = (utility[b] - utility[a]).tolist()
        samples = []
        pair = [options[a], options[b]]
        cost = 0
        for k in (1, 2):
            wind = p.guidance.further_shocks(env.steps, left, k)
            batch = stress_samples(p, pair, wind)
            if batch is None:
                break
            outcome, gap, calls = batch
            cost += calls
            values = outcome + 0.25 * np.clip(gap, 0, 1)
            diff.extend((values[1] - values[0]).tolist())
            samples.append([outcome.tolist(), gap.tolist()])
            mean, se = pair_stats(diff)
            if abs(mean - 0.06) > se:
                break
        if samples:
            w["duel"] = dict(
                pair=[a, b],
                reason=reason,
                initial=w["choice"],
                calls=cost,
                first=diff[:4],
                samples=samples,
                mean=mean,
                se=se,
            )
            w["calls"] += cost
            w["choice"] = b if mean > 0.06 + se else a
        return w

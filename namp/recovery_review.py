"""Allocate checks to local recoverability rather than similar nominal scores."""

from .confidence import ConfidenceReview
from .distant_routes import stress_samples
from .recovery import (
    POST,
    PRIOR,
    Tail,
    backup_index,
    evidence,
    features,
    pick,
    probability,
    shortlist,
)
from .timed_review import corrections


class RecoveryReview(ConfidenceReview):
    check_near = False

    def screen(self, p):
        p.guidance.observe(p.boundary.env.s, p.expected)
        return self.after_observation(p)

    def after_observation(self, p):
        return super().screen(p)

    def choose_local(self, p, trials, scores, log):
        g, env = p.guidance, p.boundary.env
        left = env.limit - env.steps
        rows = {r[0]: r for r in log["routes"]}
        x = {j: features(rows[j], left, g.scale) for j in scores}
        priors = {j: probability(PRIOR, z) for j, z in x.items()}
        indices = shortlist(scores, priors)
        first = indices[0]
        record = log["recovery"] = dict(
            scale=g.scale,
            priors=list(priors.items()),
            indices=indices,
            calls=0,
            backup_calls=0,
            reviews=[],
        )
        if priors[first] >= 0.80:
            return first
        wind = g.sequence(env.s, left)
        options = [(trials[j], trials[j].policy) for j in indices]
        batch = stress_samples(p, options, wind, "screen_calls")
        if batch is None:
            record["unpaid"] = True
            return None
        ys, gaps, calls = batch
        log["calls"] += calls
        record["calls"] = calls
        alternatives = list(corrections(left - 1))
        values = {}
        for j, y, gap in zip(indices, ys, gaps, strict=True):
            held = probability(POST, x[j] + evidence(y, gap))
            backups = []
            rescued = 0
            for sign in range(2):
                if y[sign] == 1 and gap[sign] >= p.thresholds.gap:
                    continue
                b = backup_index(j, sign, left)
                pair = [(trials[j], Tail(alternatives[b]))]
                extra = stress_samples(p, pair, wind[sign : sign + 1], "screen_calls")
                if extra is None:
                    continue
                e, h, cost = extra
                record["backup_calls"] += cost
                log["calls"] += cost
                backups.append([sign, b, int(e[0, 0]), float(h[0, 0]), cost])
                rescued += int(e[0, 0] == 1 and h[0, 0] >= p.thresholds.gap)
            value = held + (1 - held) * 0.4 * rescued / 2
            values[j] = value
            record["reviews"].append(
                dict(
                    j=j, y=y.tolist(), gap=gap.tolist(), backups=backups, held=held, value=value
                )
            )
        return pick(values, scores)

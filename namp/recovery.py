"""R245. Confidence is the probability of holding this feedback to the goal."""

from math import exp


def features(row, left, scale):
    _, gap, margin, spare, slack, _ = row
    return (
        scale / 0.17,
        min(gap, 0.6) * 3,
        margin,
        min(3, spare),
        min(0.5, slack) * 3,
        left / 8,
        float(spare == 0),
    )


def evidence(y, g):
    return (
        sum(int(v == 1) for v in y) / 2,
        sum(int(v < 0) for v in y) / 2,
        max(-0.2, min(0.5, min(g))) * 3,
    )


def probability(coef, x):
    return 1 / (1 + exp(-coef[0] - sum(a * b for a, b in zip(coef[1:], x, strict=True))))


# Frozen by benchmarks.flight245_fit on R244's R243 archive only.
PRIOR = (
    3.945888529,
    -1.313835719,
    0.792461337,
    0.286175181,
    0.252112745,
    -0.253913204,
    -1.658321347,
    0.0,
)
POST = (
    2.982206776,
    -0.712982952,
    0.460225865,
    0.203552112,
    0.139027356,
    -0.277301974,
    -1.137319268,
    0.0,
    0.150579635,
    -0.150579635,
    1.43611977,
)


def shortlist(scores, priors):
    top = max(scores, key=scores.get)
    if priors[top] >= 0.80:
        return [top]
    other = max((j for j in scores if j != top), key=priors.get, default=None)
    if other is None or priors[other] < priors[top] - 0.12:
        return [top]
    return [top, other]


def pick(values, scores):
    # Keep the original root if the evidence for switching is weak.
    first = max(scores, key=scores.get)
    best = max(values, key=values.get)
    if values[best] < 0.50:
        return None
    if values[first] >= 0.50 and values[best] - values[first] <= 0.03:
        return first
    return best


def backup_index(j, sign, left):
    # A nonzero correction still turning on the next step can return to center.
    # Otherwise counter the sign of the first observed lateral innovation.
    if j and (left + 3) // 5 > 1:
        return 0
    return 1 if sign == 0 else 3


class Tail:
    """The first command is locked. The replacement begins at endpoint one."""

    def __init__(self, policy):
        self.policy = policy
        self.remaining = 1 + policy.remaining

    def action(self, guidance, state, index):
        if not index:
            raise ValueError("the first control cannot be replaced")
        return self.policy.action(guidance, state, index - 1)

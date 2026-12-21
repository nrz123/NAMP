"""Reversible R190 diagnostics only. No overrides are installed by importing this file."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from experiments.hover190 import network_key
from namp import fine, uncertainty
from namp.attention import AttentionPriorC
from namp.graph import DEAD, FAIL, GOAL, action_key, event_of


def basis4(x):
    """Same order and float64 products as the original upper triangle."""
    a, b, c, d = x
    return np.array(
        [1.0, a, b, c, d, a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d]
    )


def quadratic(x, coeff, hessian):
    return -float(basis4(x) @ coeff), -(coeff[1:5] + hessian @ x)


def solve(choices, values, design, gradient):
    actions = tuple(r.action for r in choices)
    if actions not in design:
        x = np.stack([basis4(a) for a in actions])
        design[actions] = x.T, x.T @ x + 1e-3 * np.eye(x.shape[1])
    xt, gram = design[actions]
    coeff = np.linalg.solve(gram, xt @ values)
    x0 = actions[values.argmax()]
    kwargs = dict(method="L-BFGS-B", bounds=[(-1, 1)] * 4, options={"maxiter": 16})
    if gradient:
        h = np.zeros((4, 4))
        h[np.triu_indices(4)] = coeff[5:]
        result = fine.minimize(quadratic, x0, args=(coeff, h + h.T), jac=True, **kwargs)
    else:
        result = fine.minimize(lambda x: -float(basis4(x) @ coeff), x0, **kwargs)
    return action_key(np.clip(result.x, -1, 1))


def certain_variance(graph, i, j, cfg, decay):
    row = graph.rows[i][j]
    if graph.dead(i):
        return 0.0
    assert len(row.prob) == 1 and row.prob == row.validation and not row.inferred
    (((lab, h), weight),) = row.prob.items()
    assert weight == 1.0
    flag = event_of(lab)
    prior = cfg.unknown_std**2
    discount = decay**h
    if flag is None:
        k = graph.destination(i, lab)
        base, var = graph.regions.moments(k, prior)
        value = discount * base + row.rewards.get((lab, h), 0.0) / weight
    else:
        var = 0.0 if flag in (GOAL, FAIL, DEAD) else prior
        value = discount * (int(flag == GOAL) - int(flag == FAIL))
    # Preserve the numerical residual of the original second moment.
    # pow(x,2) and x*x may round differently even for a single outcome.
    spread = max(0.0, value**2 - value * value) / max(1, row.samples)
    return discount**2 * var + spread + prior * (1 - row.support) ** 2


@contextmanager
def probe(mode):
    # This closure is recreated per decision, with fixed weights throughout.
    assert mode in ("reuse", "gradient")
    designs, cache = {}, {}
    forward = AttentionPriorC.prior

    def prior(net, matrix, *, heads=None):
        key = network_key(matrix, heads)
        if key not in cache:
            cache[key] = forward(net, matrix, heads=heads)
        return cache[key].clone()

    def control(rows, values):
        return solve(rows, values, designs, mode == "gradient")

    with (
        patch.object(fine, "_fit_control", control),
        patch.object(AttentionPriorC, "prior", prior),
        patch.object(uncertainty, "variance", certain_variance),
    ):
        yield

"""Generate frozen route coefficients on old flights only."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax


def fit(x, y):
    # Penalized multinomial log likelihood. One equal weight per candidate.
    def loss(vector):
        w = vector.reshape(x.shape[1], y.shape[1])
        logp = log_softmax(x @ w, axis=1)
        lam = 0.25
        grad = x.T @ (np.exp(logp) - y)
        grad[1:] += lam * w[1:]
        return -np.sum(logp * y) + lam / 2 * np.sum(w[1:] ** 2), grad.ravel()

    result = minimize(
        loss,
        np.zeros(x.shape[1] * y.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    assert result.success
    return result.x.reshape(x.shape[1], y.shape[1])


def train(source, output):
    with source.open() as fp:
        rows = list(csv.DictReader(fp))
    assert rows and all(340101 <= int(r["seed"]) <= 347124 for r in rows)
    x = np.array([json.loads(r["features"]) for r in rows])
    y = np.array(
        [
            [int(r[k]) / int(r["draws"]) for k in ("success", "post", "other", "cross")]
            for r in rows
        ]
    )
    assert np.allclose(y[:, :3].sum(1), 1)
    w = fit(x, y[:, :3])
    v = fit(x, np.column_stack([y[:, 3], 1 - y[:, 3]]))
    arr = np.column_stack([w, v[:, 0] - v[:, 1]])
    with output.open("w") as fp:
        print(
            '"""R258 development set. Regenerate with benchmarks.flight259_fit."""\n', file=fp
        )
        print("WEIGHTS = (", file=fp)
        for row in arr:
            print("    (" + ", ".join(f"{z:.9f}" for z in row) + "),", file=fp)
        print(")", file=fp)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("training", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    train(a.training, a.output)

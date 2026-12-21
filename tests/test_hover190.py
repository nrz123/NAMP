"""Audit-only optimizations must leave the production R189 implementation intact."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.hover190 import network_key, timing
from experiments.hover190_probe import basis4, certain_variance, probe, quadratic, solve
from namp import fine, uncertainty
from namp.attention import AttentionPriorC
from namp.graph import DEAD, FAIL, GOAL
from scenarios.hover180 import Hover


class AuditTests(unittest.TestCase):
    def test_basis_and_analytic_gradient(self):
        rng = np.random.default_rng(190)
        for _ in range(10):
            x = rng.uniform(-1, 1, 4)
            coeff = rng.normal(size=15)
            h = np.zeros((4, 4))
            h[np.triu_indices(4)] = coeff[5:]
            np.testing.assert_array_equal(basis4(x), fine.basis(x))
            score, gradient = quadratic(x, coeff, h + h.T)
            self.assertEqual(score, -float(fine.basis(x) @ coeff))
            eps = 1e-5
            difference = [
                (fine.basis(x - v) @ coeff - fine.basis(x + v) @ coeff) / (2 * eps)
                for v in eps * np.eye(4)
            ]
            np.testing.assert_allclose(gradient, difference, atol=1e-9, rtol=0)

    def test_design_cache_keys(self):
        rng = np.random.default_rng(190)
        rows = [SimpleNamespace(action=tuple(a)) for a in Hover.actions]
        cache = {}
        for actions in (rows, rows, rows[::-1]):
            v = rng.normal(size=len(rows))
            self.assertEqual(solve(actions, v, cache, False), fine._fit_control(actions, v))
        self.assertEqual(len(cache), 2)

    def test_variance_specialization(self):
        class Graph:
            @staticmethod
            def dead(i):
                return False

            @staticmethod
            def destination(i, lab):
                return (1,)

            @staticmethod
            def resolve(i, lab):
                return ("unknown", (1,))

        g = Graph()
        g.store = g.regions = SimpleNamespace(moments=lambda k, v: (np.float64(0.113), 0.002))
        g.point_ix = {}
        cfg = SimpleNamespace(unknown_std=0.06)
        for lab in (GOAL, FAIL, DEAD, ("delta", (1,))):
            prob = {(lab, 1): 1.0}
            r = SimpleNamespace(
                prob=prob,
                validation=prob,
                rewards={(lab, 1): np.float64(0.03467)},
                support=0.6,
                samples=1,
                inferred=False,
            )
            g.rows = [[r]]
            self.assertEqual(
                certain_variance(g, 0, 0, cfg, 0.97), uncertainty.variance(g, 0, 0, cfg, 0.97)
            )

    def test_cache_scope_and_restore(self):
        import torch
        from scipy.sparse import csr_matrix

        x = csr_matrix([[0.0, 1.0], [2.0, 0.0]])
        h = torch.tensor([1, 0])
        self.assertNotEqual(network_key(x, h), network_key(x, h.flip(0)))
        self.assertNotEqual(network_key(x, h), network_key(2 * x, h))
        orig = fine._fit_control, uncertainty.variance, AttentionPriorC.prior
        with patch.object(AttentionPriorC, "prior", return_value=torch.ones(2)) as forward:
            for n in (1, 2):
                with probe("reuse"):
                    for _ in range(2):
                        AttentionPriorC.prior(None, x, heads=h)
                    self.assertEqual(forward.call_count, n)
        self.assertEqual(orig, (fine._fit_control, uncertainty.variance, AttentionPriorC.prior))

    def test_clock_restored_on_error(self):
        import gc
        from collections import Counter

        callbacks = list(gc.callbacks)
        fn = fine.minimize
        totals = Counter()
        with self.assertRaises(RuntimeError), timing(totals):
            raise RuntimeError("interrupt")
        self.assertEqual(callbacks, gc.callbacks)
        self.assertIs(fn, fine.minimize)
        self.assertGreater(totals["other"], 0)

"""Stationary joint dynamics and demand-driven frontier admission."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import flight224, flight225
from namp.fixed_grid import Window
from namp.oracle_reuse import Expansion, ReusingInterfaces, reuse_interfaces


class Reuse(TestCase):
    def test_strict_same_search_and_actual_billing(self):
        old = flight224.make(224101, "forward")
        new = flight225.make(224101, "forward")
        self.assertEqual(len(new.regions.banks), 1)
        for p in (old, new):
            p.boundary.env.begin()
            d = p.plan()
            stats = p.metrics
            self.assertEqual(p.boundary.env.calls, 57 + stats["oracle_samples"])
            self.assertEqual(
                stats["oracle_samples"],
                stats["fine_calls"] + stats["face_calls"] + stats["continuous_calls"],
            )
            if p is old:
                baseline = d
            else:
                self.assertEqual(d.action, baseline.action)
                self.assertEqual(d.passes, baseline.passes)
                self.assertEqual(d.candidates, baseline.candidates)
                for a, b in zip(d.credits, baseline.credits, strict=True):
                    np.testing.assert_array_equal(a.matrix.toarray(), b.matrix.toarray())
                self.assertEqual(stats["calibration_hits"], len(p.actions))
                self.assertGreater(stats["translated_predictions"], 0)
                self.assertGreater(stats["deferred_face_draws"], 0)
                self.assertEqual(
                    old.boundary.env.calls - p.boundary.env.calls,
                    stats["translated_predictions"] + stats["calibration_hits"],
                )
                for key in ("interfaces", "connected_faces", "interface_budget_skips"):
                    self.assertEqual(old.metrics[key], stats[key])
        self.assertIsNot(new.interface_motion, flight225.make(224101, "near").interface_motion)
        with self.assertRaises(ValueError):
            reuse_interfaces(new, (0,))

    def test_calibration_exact_root_only(self):
        p = flight225.make(224101, "near")
        b = p.boundary
        # A real state can move within its cell. Do not fetch a prediction
        # from its previous occupant, even for an arbitrarily small shift.
        b.env.s[0] += 1e-12
        b.env.begin()
        d = p.plan()
        self.assertEqual(p.metrics["calibration_hits"], 0)
        self.assertEqual(b.env.calls, 57 + p.metrics["oracle_samples"])
        self.assertEqual(tuple(b.env.s), p.window.origin)
        p.execute(d)
        b.env.begin()
        p.plan()
        self.assertEqual(p.metrics["calibration_hits"], 0)

    def test_recheck_window_after_reuse(self):
        p = flight225.make(224101, "forward")
        b = p.boundary
        p.window = Window(p)
        p.plan_root = b.root()
        cell = b.point(p.plan_root)
        first = ReusingInterfaces().probe(p, cell)
        self.assertTrue(first)
        calls = b.env.calls
        # Another decision, same immutable calibration grid and physical
        # source, but this window accepts the source and rejects all landings.
        with patch.object(p.window, "contains", side_effect=[True] + [False] * len(p.actions)):
            self.assertEqual(ReusingInterfaces().probe(p, cell), [])
        self.assertEqual(b.env.calls, calls)
        self.assertEqual(p.metrics["translated_predictions"], len(p.actions))

    def test_admit_merged_mass_before_physics(self):
        for v in (-1, 1, float("nan")):
            with self.assertRaises(ValueError):
                Expansion(face_floor=v)
        u = ReusingInterfaces()
        p = SimpleNamespace(
            expansion=Expansion(0.01, 0.02), metrics=Counter(), grid_rules=flight224.DEFAULT
        )
        self.assertTrue(u.expand(p, 0.02, fine=False))
        self.assertFalse(u.expand(p, 0.015, fine=False))
        self.assertTrue(u.expand(p, 0.015, fine=True))
        arrivals = Counter({1: 0.012, 2: 0.009})
        witnesses = {1: Counter({10: 0.006, 11: 0.006}), 2: Counter({12: 0.009})}
        edges = SimpleNamespace(admissions=lambda: (arrivals, witnesses))
        chain = SimpleNamespace(layers=[{}], seen_unknown=set())
        active = []
        self.assertEqual(u.admit_fine(p, active, SimpleNamespace(n=1), chain, edges), {1: 1})
        self.assertEqual(active, [10])
        self.assertEqual(arrivals[2], 0.009)

    def test_screened_graph_preserves_mass(self):
        p = flight225.make(224101, "middle", expansion=Expansion(0.001, 0.001))
        p.boundary.env.begin()
        d = p.plan()
        self.assertGreater(p.metrics["fine_skips"] + p.metrics["face_skips"], 0)
        self.assertEqual(p.metrics["interface_draws"], p.metrics["interfaces"] * 4)
        self.assertTrue(d.credits)
        for chain in p.chain_cache.values():
            self.assertLess(chain["mass_error"], 1e-9)

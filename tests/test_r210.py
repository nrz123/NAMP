"""Cross-scale values inform Q without terminating the extra root search."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_matrix import dx, graph, planner, row
from test_root_coverage import Branches

from experiments import flight210
from namp import AnchorRegion, Config, RegionField, RegionPlanner, StateDomain, fine, policy
from namp.coordinates import FineFrame
from namp.graph import FAIL, GOAL, Model
from namp.mapped import MappedField
from namp.matrix import MatrixModel


class R210(unittest.TestCase):
    def test_twelve_dimensions_once_for_both_signs(self):
        for cls in (RegionField, MappedField):
            for domain in (None, StateDomain(((-4.0, 4.0),) * 12)):
                f = cls(FineFrame((1,) * 12, (0,) * 12), domain=domain)
                f.start_queries()
                key = (0,) * 12
                small = f.view(key)
                big = f.view((2,) * 12)
                for sign in (-1, 1):
                    big.update_region(key, sign * 0.8, 0, 0.16)
                    self.assertAlmostEqual(small[key], sign * 0.2)
                    self.assertAlmostEqual(small.variances[key], 0.01)
                    self.assertEqual(small.provenance(key), "inherited")
                    self.assertFalse(small.covered(key))
                    self.assertEqual(big.provenance(key), "local")
                    self.assertEqual(small.lookup(key).width, (4,) * 12)
                    self.assertAlmostEqual(small[key], sign * 0.2)
                    self.assertAlmostEqual(big[key], sign * 0.8)

    def test_clipped_geometry_and_replay(self):
        for cls in (RegionField, MappedField):
            for replay in (False, True):
                f = cls(
                    FineFrame((0.25, 1), (0, 0)),
                    domain=StateDomain(((0, 1), None)),
                    replay_r209=replay,
                )
                f.view((1, 0)).update_region((0, 0), 1, 0)
                view = f.view((0, 0))
                # Effective x overlap is 1/2. Unchanged y contributes 1.
                self.assertAlmostEqual(view[0, 0], 0.5 if replay else 0.5**0.5)
                self.assertEqual(view.covered((0, 0)), replay)
                self.assertEqual(view.provenance((2, 0)), "missing")

    def test_current_source_wins_even_for_zero_and_live_cache(self):
        for cls in (RegionField, MappedField):
            for domain in (None, StateDomain(((-5, 5),))):
                f = cls(FineFrame((1,), (0,)), domain=domain)
                f.start_queries()
                a, b = f.view((0,)), f.view((2,))
                a.update_region((1,), 0, 0)
                self.assertTrue(a.covered((1,)))
                b.update_region((0,), 0, 0)
                self.assertEqual(a[1,], 0)
                self.assertFalse(a.covered((1,)))
                a.update_region((1,), 0, 0)
                self.assertTrue(a.covered((1,)))
                f.compact()
                if cls is MappedField:
                    f.release_queries()
                self.assertTrue(a.covered((1,)))
                self.assertFalse(a.covered((-1,)))

    def test_anchors_and_terminal_edges(self):
        p = planner([AnchorRegion((0.5,), (1.5,), 1)])
        g = graph(p, Model, [[row({dx(1): 0.25, GOAL: 0.5, FAIL: 0.25})]])
        self.assertEqual(g.store.provenance((1,)), "anchor")
        self.assertEqual(policy.root_pending(g), [0.0])

    def test_inside_and_outside_do_not_confuse_value_and_coverage(self):
        for kind in (Model, MatrixModel):
            p = planner()
            g = graph(p, kind, [[row({dx(1): 0.6, dx(2): 0.4})], [row({GOAL: 1})]])
            p.regions.view((3,)).update_region((0,), 0.8, 0)
            self.assertEqual(policy.root_missing(g), [0.0])
            self.assertEqual(policy.root_pending(g), [1.0])
            self.assertAlmostEqual(g.scores()[0, 0], 0.09)
            g.store.update_region((1,), 0, 0)
            self.assertEqual(policy.root_pending(g), [0.4])
            g.store.update_region((2,), 0, 0)
            self.assertEqual(policy.root_pending(g), [0.0])

    def test_admission_prefers_inherited_over_evaluated(self):
        p = SimpleNamespace(c=Config(budget=2, budget_cap=2), point_budget=2, metrics=Counter())
        f = RegionField(FineFrame((1,), (0,)))
        f.view((3,)).update_region((0,), 0, 0)
        g = SimpleNamespace(n=1, root_choice=0, store=f.view((0,)))
        g.store.update_region((1,), 0, 0)
        edges = [
            (0, ("unknown", (1,)), 1, 0.8, {1: 0.8}),
            (0, ("unknown", (2,)), 1, 0.2, {2: 0.2}),
        ]
        self.assertEqual(fine._admit(p, [0], g, edges), {(2,): 1})

    def test_extra_pass_with_inherited_only_and_cap(self):
        cfg = Config(value_iterations=2, root_extra_iterations=1, max_scales=1, fit=False)
        p = RegionPlanner(Branches(1), cfg, engine="direct")
        p.boundary.frame = FineFrame((1, 0.5), (0, 0))
        p.regions.view((3, 3)).update_region((0, 0), 0.4, 0)
        d = p.plan()
        self.assertEqual(len(d.passes), 3)
        self.assertFalse(any(d.passes[0]["missing"]))
        self.assertTrue(any(d.passes[0]["pending"]))
        self.assertIsNotNone(d.passes[2]["target"])
        self.assertTrue(any(d.passes[-1]["pending"]))

    def test_no_escape_in_planning_or_execution(self):
        p = flight210.make(210201, "reverse", "r210", RegionPlanner)
        p.boundary.env.begin()
        with patch.object(policy, "execution_choice", side_effect=AssertionError):
            for _ in range(3):
                p.boundary.env.begin()
                d = p.plan()
                self.assertTrue(d.credits)
                self.assertTrue(np.isfinite(d.action).all())
                p.execute(d)
        self.assertEqual(p.stalls, 0)

    def test_identical_experiment_inputs(self):
        a, b = [flight210.make(210201, "still", arm, RegionPlanner) for arm in flight210.ARMS]
        self.assertEqual(a.c, b.c)
        self.assertEqual(a.boundary.frame, b.boundary.frame)
        self.assertEqual(a.regions.grid.transfer_dimension, 1)
        self.assertEqual(b.regions.grid.transfer_dimension, 12)
        self.assertTrue(a.replay_escape)
        self.assertFalse(b.replay_escape)
        for group in ("a", "b"):
            pairs = flight210.tasks(group)
            self.assertEqual(len(set(pairs)), 14)
            self.assertFalse(set(flight210.TEST).intersection(c for c, t in pairs))

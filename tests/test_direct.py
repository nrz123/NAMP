"""Direct planning expands only realized successors, with no adaptive draws."""

import unittest
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from experiments.hover180 import CFG, Hover
from experiments.hover180_run import Exhausted, Meter
from namp import RegionPlanner
from namp.coordinates import FineFrame
from namp.direct import DirectUpdates
from namp.graph import DEAD, FAIL, event_of
from namp.sampling import label
from namp.training import _digest


def setup(c, *, limit_by_span=True):
    env = Hover(c)
    p = RegionPlanner(env, CFG, limit_by_span=limit_by_span)
    bd = p.boundary
    bd.frame = FineFrame(tuple(r["width"] for r in bd.precision), bd.frame.origin)
    return env, p


class DirectTests(unittest.TestCase):
    def test_multi_scale_without_sampling_or_backfill(self):
        # Exercise the historical and span-limited multiscale paths separately.
        self.check_multi_scale(*setup(189001, limit_by_span=False))
        self.check_multi_scale(*setup(189003))

    def test_short_chain_never_forces_an_expansion(self):
        env, p = setup(189001)
        d = p.plan()
        self.assertTrue(all(not r["path"] for r in d.passes))
        self.assertGreater(p.metrics["span_stops"], 0)
        self.assertEqual(p.metrics["prior_calls"], 0)
        self.assertFalse(d.credits)
        self.assertEqual(env.steps, 0)

    def check_multi_scale(self, env, p):
        self.assertEqual(p.engine, "direct")
        visited = []

        def inspect(levels, graph, phase):
            if phase != "begin":
                return
            visited.append(tuple(graph.exp))
            for group in graph.rows:
                for row in group:
                    self.assertFalse(row.inferred)
                    self.assertEqual(list(row.prob.values()), [1.0])
                    if graph.source_exp is not None:
                        self.assertFalse(row.front)
                    else:
                        self.assertIs(row.validation, row.prob)
                        self.assertEqual(row.samples, 1)

        p.observe_backup = inspect
        x = env.s.copy()
        start = env.calls
        with ExitStack() as stack:
            for name in (
                "sampling.bank",
                "sampling.ensure",
                "sampling.estimate",
                "sampling.raw_row",
                "sampling.suffix",
                "frontier.find_additions",
                "abstraction._interpolate",
            ):
                stack.enter_context(patch("namp." + name, side_effect=AssertionError(name)))
            d = p.plan()
            np.testing.assert_array_equal(env.s, x)
            self.assertEqual(env.steps, 0)
            self.assertEqual(len(visited), sum(1 + len(it["path"]) for it in d.passes))
            self.assertGreater(p.metrics["prior_calls"], 0)
            self.assertEqual(p.metrics["direct_rows"], env.calls - start)
            self.assertEqual(p.metrics["oracle_samples"], env.calls - start)
            self.assertGreater(p.metrics["batch_launches"], 0)
            self.assertFalse(p.raw or p.sample_banks or p.regions.slots)
            for action, _ in d.candidates:
                expected = env.transition(x, action)
                actual = p.boundary._states[p.root_predictions[action]]
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            rev = p.regions.revision
            p.execute(d)
            self.assertEqual(p.regions.inherited_through, rev)
            self.assertFalse(p.root_predictions)
            self.assertEqual(env.steps, 1)
            p.plan()
            self.assertGreater(p.regions.revision, rev)
            for metric in (
                "coarse_frontier_added",
                "interpolated_points_built",
                "sample_refinements",
            ):
                self.assertEqual(p.metrics[metric], 0)
            self.assertFalse(p.sample_banks)

    def test_same_cell_distinct_physical_sources(self):
        env, p = setup(189002)
        sim = p.boundary
        a = p.plan_root = sim.root()
        point = sim.point(a)
        b = sim.realize(np.asarray(point) + 0.25)
        self.assertNotEqual(a, b)
        self.assertEqual(point, sim.point(b))
        updates = DirectUpdates()
        start = env.calls
        for h in (a, b, a):
            rows = updates.representatives(p, h)
            for row in rows:
                t = updates.targets[h, row.action]
                self.assertEqual(row.raw, {label(p, point, t): 1.0})
        self.assertEqual(env.calls - start, 2 * len(p.actions))
        self.assertNotEqual(updates.targets[a, p.actions[0]], updates.targets[b, p.actions[0]])
        self.assertIs(updates.row(p, a, p.actions[0]), updates.blocks[a][0])

    def test_outcome_and_self_loop(self):
        env, p = setup(189003)
        sim = p.boundary
        h = p.plan_root = sim.root()
        zero = p.actions[0]
        updates = DirectUpdates()
        with patch.object(env, "predict", side_effect=lambda s, a: s.copy()):
            row = updates.row(p, h, zero)
            self.assertEqual(row.prob, {(DEAD, 1): 1.0})
            self.assertFalse(row.front)
        y = env.s.copy()
        y[2] = 1.01
        with patch.object(env, "predict", return_value=y):
            row = updates.row(p, h, p.actions[1])
            self.assertEqual(event_of(next(iter(row.prob))[0]), FAIL)
            self.assertFalse(row.front)

    def test_wind_and_cell_sample_parameters_do_not_enter_the_plan(self):
        env, p = setup(189004)
        env2 = Hover(189004)
        env2.resample_future(3701)
        other = RegionPlanner(env2, replace(CFG, samples=6, sample_cap=16, interp_budget=0))
        other.boundary.frame = p.boundary.frame
        a, b = p.plan(), other.plan()
        self.assertEqual(_digest([a.candidates, a.passes]), _digest([b.candidates, b.passes]))
        self.assertEqual(env.calls, env2.calls)
        p.execute(a)
        other.execute(b)
        self.assertFalse(np.array_equal(env.s, env2.s))

    def test_hard_budget_and_engine_selection(self):
        env = Meter(189005)
        p = RegionPlanner(env, CFG)
        env.ceiling = env.calls + 6
        with self.assertRaises(Exhausted):
            p.plan()
        self.assertEqual(env.calls, env.ceiling)
        self.assertFalse(p.regions.slots)
        self.assertEqual(env.steps, 0)
        self.assertIsNone(p._decision_ticket)
        with self.assertRaises(ValueError):
            RegionPlanner(env, replace(CFG, use_b=True), engine="direct")
        self.assertEqual(RegionPlanner(Hover(189005), CFG, engine="mapped").engine, "mapped")


if __name__ == "__main__":
    unittest.main()

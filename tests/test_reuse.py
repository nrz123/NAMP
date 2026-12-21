"""Regression cases for decision-local R186 caches and batched physics."""

import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.hover180 import CFG, Hover
from experiments.hover180_run import Exhausted, Meter
from experiments.hover184 import run
from namp import RegionPlanner, policy
from namp.attention import adaptive_input
from namp.coordinates import FineFrame
from namp.graph import DEAD, Row, discounted_coefficients
from namp.matrix import MatrixModel
from namp.regional import RegionalMemory
from namp.reuse import CachedUpdates
from namp.training import _digest
from scenarios.tanks import Dual


def action(delta):
    label = DEAD if delta is None else ("delta", (delta,))
    data = {(label, 1): 1.0}
    return Row((0,), data, discounted_coefficients(data, 0.9), 0.0, {}, {1}, data)


class ReuseTests(unittest.TestCase):
    def test_patch_growth_shrink_relink_and_revision(self):
        memory = RegionalMemory(())
        field = memory.bind(SimpleNamespace(frame=FineFrame((1,), (0,)), env=None))
        p = SimpleNamespace(
            regions=field,
            metrics=Counter(),
            chain_cache={},
            visits=defaultdict(Counter),
            branch_anchors=set(),
            c=CFG,
        )
        updates = CachedUpdates()
        updates.begin()
        rows = [[action(1), action(-1)], [action(2)], [action(-1)], [action(None)]]
        for size, width in (
            (1, 1),
            (2, 2),
            (4, 2),
            (2, 1),
            (4, 1),
            (4, 2),
            (15, 2),
            (1, 1),
            (3, 2),
        ):
            choices = [rows[0][:width]] + [rows[min(i, 3)] for i in range(1, size)]
            pts = [(i,) for i in range(size)]
            groups = [[] for _ in pts]
            g = updates.model(p, groups, choices, (0,), pts)
            ref = MatrixModel(groups, choices, (0,), pts)
            for x in (ref, g):
                memory.attach(p, x)
                policy.bind_bonus(p, x)
            for name in ("b", "D", "bonus"):
                np.testing.assert_array_equal(getattr(ref, name), getattr(g, name))
            np.testing.assert_array_equal(ref.scores(), g.scores())
            np.testing.assert_array_equal(ref.plan_select(), g.plan_select())
            for i, rs in enumerate(choices):
                for j in range(len(rs)):
                    self.assertEqual(ref.transitions(i, j), g.transitions(i, j))
            g.dirty.clear()
        field.view((0,)).update_region((-1,), 0.99, 0.75)
        self.assertEqual(g.plan_select()[0], 1)
        g.root_choice = 0
        self.assertEqual(g.plan_select()[0], 0)
        g.root_choice = None
        self.assertEqual(g.plan_select()[0], 1)
        self.assertGreater(p.metrics["buffer_reuses"], 0)
        self.assertGreater(p.metrics["incoming_relinked"], 0)

    def test_inputs_share_only_unchanged_features(self):
        updates = CachedUpdates()
        env = SimpleNamespace(s=np.array([0.1]), search_context=lambda s: s.copy())
        p = SimpleNamespace(c=CFG, metrics=Counter(), boundary=SimpleNamespace(env=env))
        graph = SimpleNamespace(exp=np.array([0]), points=[(1,), (2,), (CFG.c_window + 5,)])
        z = {"root": 0, "arrivals": {0: 1.0, 1: 0.25}}
        a = updates.inputs(p, graph, z)
        self.assertIs(a, updates.inputs(p, graph, z))
        self.assertIs(a[0], a[1])
        self.assertIs(a[0].matrix, a[3].matrix)
        self.assertEqual(a[0].context, ())
        for i in range(4):
            if i < 2:
                z["arrivals"][2] = 0.2 / (i + 1)
            elif i == 2:
                graph.exp[0] += 1
            else:
                env.s[0] += 0.001
            b = updates.inputs(p, graph, z)
            self.assertIsNot(a, b)
            full, matrix, key = adaptive_input(graph, z, CFG, env.s)
            self.assertEqual((b[1], b[3].context), (full, key))
            np.testing.assert_array_equal(b[2].toarray(), matrix.toarray())
            a = b
        self.assertEqual(p.metrics["c_input_hits"], 1)

    def test_rollouts_charge_pairs_and_leave_real_wind_alone(self):
        rng = np.random.default_rng(986)
        e, ref = Hover(186105), Hover(186105)
        x = rng.uniform(-1, 1, (77, 12))
        x[0] = 0
        u = rng.uniform(-1, 1, (77, 4))
        expected = [ref.transition(s, a) for s, a in zip(x, u, strict=True)]
        np.testing.assert_allclose(e.predict_many(x, u), expected, rtol=0, atol=2e-15)
        self.assertEqual((e.calls, e.steps), (77, 0))
        self.assertEqual(e.predict_many(x[:0], u[:0]).shape, (0, 12))
        with self.assertRaises(ValueError):
            e.predict_many(x, u[:-1])
        np.testing.assert_array_equal(e.step(u[0]), ref.step(u[0]))
        meter = Meter(186105)
        meter.ceiling = 13
        with self.assertRaises(Exhausted):
            meter.predict_many(x, u)
        self.assertEqual((meter.calls, meter.steps), (13, 0))
        with self.assertRaises(Exhausted):
            meter.predict(x[0], u[0])

    def test_batch_omits_absorbed_and_cached_samples(self):
        env = Hover(186105)
        p = RegionPlanner(env, CFG, engine="batch")
        k = p.boundary.root()
        dead = np.zeros(12)
        dead[2] = 1.01
        terminal = p.boundary.register(dead)
        sources = ([k, terminal], [terminal, k])
        updates = CachedUpdates()
        calls = env.calls
        with patch("namp.sampling.bank", return_value=sources):
            result = updates.prepare_rows(p, k)
            self.assertEqual(result, updates.prepare_rows(p, k))
        self.assertTrue(all(r[0][1] == r[1][0] == terminal for r in result))
        self.assertEqual(env.calls - calls, 2 * len(p.actions))
        self.assertEqual(p.metrics["batch_launches"], 1)
        self.assertEqual(p.metrics["oracle_samples"], env.calls - calls)

    def test_no_batch_api_falls_back_to_scalar(self):
        p = RegionPlanner(Dual(5), engine="batch")
        p.plan()
        self.assertGreater(p.metrics["oracle_samples"], 0)
        self.assertEqual(p.metrics["batch_launches"], 0)

    def test_complete_plan_agrees_with_r185(self):
        base = run(186101, "on_all", "audit", engine="matrix")
        result = run(186101, "on_all", "audit", engine="batch")
        self.assertIsNone(result["stop"])
        for k in ("calls", "graphs", "paths", "action", "candidates", "work"):
            self.assertEqual(_digest(base[k]), _digest(result[k]), k)
        self.assertEqual(base["details"]["decision"], result["details"]["decision"])
        count = result["details"]["reuse"]
        self.assertGreater(count["batch_launches"], 0)
        self.assertEqual(
            count["c_input_hits"] + count["c_input_builds"], sum(map(len, result["paths"]))
        )


if __name__ == "__main__":
    unittest.main()

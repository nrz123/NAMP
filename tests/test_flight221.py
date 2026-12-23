import unittest
from collections import Counter

import numpy as np

from experiments.flight221 import make
from experiments.flight_training import Frozen
from experiments.hover180_run import Exhausted
from scenarios.flight221 import FlightMotion


class FlightSplitTests(unittest.TestCase):
    def setUp(self):
        self.p = make(221201, "near", "split", Frozen)
        self.b = self.p.boundary
        self.b.env.begin()
        self.cache = FlightMotion(self.b)
        self.stats = Counter()

    def test_reuse_with_full_state_and_distinct_controls(self):
        b = self.b
        x = b.env.s.copy()
        for i in range(5):
            x[:3] += [0.03, -0.02, 0.013]
            if i == 2:
                x[6:9] += [0.2, -0.5, 0.11]
            if i == 3:
                x[9] = np.nextafter(x[9], np.inf)
            acts = self.p.actions if i != 4 else self.p.actions[::-1]
            ids = self.cache.predict(b.register(x), acts, self.stats)
            expected = b.env.predict_many(np.tile(x, (len(acts), 1)), acts)
            yy = [b._states[j] for j in ids]
            np.testing.assert_allclose(yy, expected, atol=1e-12, rtol=0)
            for j, y in zip(ids, expected):
                self.assertEqual(b.point(j), b.point(b.register(y)))
                self.assertEqual(b.event(j), b.env.event(y))
        self.assertEqual(self.stats["velocity_hits"], 17)
        self.assertEqual(self.stats["translated_predictions"], 34)
        self.assertEqual(self.stats["oracle_samples"], 51)

    def test_boundary_rechecks_count_and_budget(self):
        b = self.b
        acts = self.p.actions[:1]
        j = self.cache.predict(b.root(), acts, self.stats)[0]
        x = b.env.s.copy()
        x[6] += 0.1
        x[2] += 1 - b._states[j][2]
        y = self.cache.predict(b.register(x), acts, self.stats)[0]
        self.assertEqual(self.stats["velocity_rechecks"], 1)
        self.assertEqual(self.stats["oracle_samples"], 2)
        np.testing.assert_array_equal(b._states[y], b.env.predict_many(x[None], acts)[0])
        b.env.ceiling = b.env.calls
        with self.assertRaises(Exhausted):
            self.cache.predict(b.register(x), acts, self.stats)
        self.assertEqual(self.stats["velocity_hits"], 0)

    def test_same_full_plan(self):
        rows = []
        for arm in ("off", "coarse", "split"):
            p = make(218203, "forward", arm, Frozen)
            p.boundary.env.begin()
            d = p.plan()
            rows.append((d.action, d.passes, p.metrics["geometry_actions"]))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[0], rows[2])
        self.assertGreater(rows[0][-1], 0)

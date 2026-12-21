"""Small exact regression fixtures for dynamic graph and suffix invalidation."""

import random
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from experiments.hover183 import CASES, METHODS, specs
from namp import policy
from namp.diffusion import diffuse
from namp.graph import DEAD, FAIL, GOAL, REPEAT, Model, Row, discounted_coefficients
from namp.incremental import Updates


def delta(x):
    return "delta", (x,)


def row(*edges):
    law = {(label, 1): p for label, p in edges}
    return Row((0,), law, discounted_coefficients(law, 0.93), 0.0, {}, {5}, law)


def step(x):
    return row((delta(x), 1.0))


class DynamicGraphTests(unittest.TestCase):
    def setUp(self):
        self.updates = Updates()
        self.p = SimpleNamespace(
            c=SimpleNamespace(depth=12, beta_min=0.01, beta_max=0.06, anchor_rate=0.1),
            branch_anchors=set(),
            chain_cache={},
            visits=defaultdict(Counter),
            metrics=Counter(),
        )
        self.store = {(i,): i / 9 for i in range(-5, 12)}

    def compare(self, points, rows, choice=None):
        args = ([[] for _ in points], rows, (1,), [(x,) for x in points], (0,), 0)
        ref = Model(*args)
        dyn = self.updates.model(self.p, *args)
        for g in [ref, dyn]:
            g.root_choice = choice
            g.store = self.store
            policy.bind_bonus(self.p, g)
        self.assertEqual(ref._outside, dyn._outside)
        self.assertEqual(ref._dead, dyn._dead)
        for x, y in [
            (ref.D, dyn.D),
            (ref.b, dyn.b),
            (ref.bonus, dyn.bonus),
            (ref.scores(), dyn.scores()),
        ]:
            self.assertEqual(x.shape, y.shape)
            self.assertEqual(x.tobytes(), y.tobytes())
        baseline = diffuse(self.p, ref)
        new = diffuse(self.p, dyn)
        np.testing.assert_array_equal(baseline["selected"], new["selected"])
        for k in ("paths", "layers", "events", "front", "anchors", "mass_error", "arrivals"):
            self.assertEqual(baseline[k], new[k], k)
        for k in ("events", "front", "arrivals"):
            self.assertEqual(list(baseline[k].items()), list(new[k].items()))
        return dyn, new

    def test_append_first_arrivals(self):
        source = step(1)
        mid = row((delta(1), 0.6), (delta(2), 0.4))
        mid.front = {(delta(1), 1): {8: 0.6}}
        r = [[source], [mid]]
        g, _ = self.compare([0, 1], r)
        h, chain = self.compare([0, 1, 2], r + [[step(-1)]])
        self.assertIs(g, h)
        self.assertIs(source, h.rows[0][0])
        self.assertEqual(chain["events"][REPEAT], 0.6)
        self.assertEqual(self.p.metrics["prefix_nodes_reused"], 1)
        self.assertEqual(self.p.metrics["incoming_relinked"], 1)
        self.assertEqual(sum(chain["events"].values()), 1)

    def test_repeated_target_dead_bonus_and_action_changes(self):
        root = row((delta(1), 0.2), (delta(2), 0.5), (("delta", (2,), GOAL), 0.3))
        other = step(-1)
        rows = [[root, other], [step(1)]]
        self.compare([0, 1], rows, 0)
        g, chain = self.compare([0, 1, 2], rows + [[row((DEAD, 1.0))]], 0)
        self.assertEqual(chain["events"][GOAL], 0.3)
        self.assertEqual(chain["events"][REPEAT], 0.2)
        self.assertEqual(g.bonus[1, 0], 0.0)
        live = rows + [[row((FAIL, 1.0))]]
        _, chain = self.compare([0, 1, 2], live, 0)
        self.assertGreater(g.bonus[1, 0], 0.0)
        self.assertEqual(chain["events"][FAIL], 0.5)
        self.compare([0, 1, 2], live, 1)
        self.compare([0, 1, -1], rows + [[step(2)]], 1)

    def test_reorder_and_replace_overlapping_interpolation_suffix(self):
        rng = random.Random(183)
        bank = [
            step(-2),
            step(1),
            row((DEAD, 1.0)),
            row((FAIL, 0.1), (delta(1), 0.5), (delta(2), 0.4)),
            row((delta(4), 0.15), (delta(3), 0.15), (delta(2), 0.7)),
        ]
        coords = [0, 1, 2, 3]
        rows = [[step(1)] for _ in coords]
        for _ in range(120):
            start = rng.randint(1, len(coords))
            coords = coords[:start] + rng.sample(
                sorted(set(range(1, 10)) - set(coords[:start])),
                rng.randint(0, min(4, 10 - start)),
            )
            rows = rows[:start] + [rng.sample(bank, rng.randint(1, 4)) for i in coords[start:]]
            if rng.random() < 0.5:
                rows[rng.randrange(len(rows))] = rng.sample(bank, rng.randint(1, 4))
            self.compare(coords, rows)
        self.updates.begin()
        self.assertFalse(self.updates.graphs)

    def test_same_layer_merge_after_new_path(self):
        r = [[row((delta(1), 0.5), (delta(2), 0.5))], [step(2)], [step(1)]]
        self.compare([0, 1, 2], r)
        _, result = self.compare([0, 1, 2, 3], r + [[step(-3)]])
        self.assertEqual(result["arrivals"][3], 1.0)
        self.assertEqual(result["events"][REPEAT], 1.0)
        self.assertGreater(self.p.metrics["index_rows_retained"], 0)

    def test_schedule(self):
        for mode in ("long", "main"):
            jobs = list(specs(None, None, [mode]))
            self.assertEqual(len(jobs), len(CASES) * 2)
            for stream in (0, 1):
                order = Counter(a for _, c, a, _ in jobs[::2] if c % 2 == stream)
                self.assertEqual(order, Counter({k: 16 for k in METHODS}))


if __name__ == "__main__":
    unittest.main()

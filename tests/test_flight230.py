"""Entry evidence is local to the incoming frontier, never a new simulator step."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import flight226, flight229, flight230
from namp.entry import EntryPassage, adjust, exits
from namp.graph import DEAD, FAIL, GOAL, move
from namp.interface import LIVE, face_row
from namp.progress import review


def trace(points, stop=None, radius=8.0):
    paths = np.array(points, float)
    labels = np.zeros((len(paths), paths.shape[1] - 1), int)
    if stop is not None:
        labels[0, stop] = -1
    return exits(paths, labels, (0.0, 0.0), (1.0, 1.0), (0.0, 0.0), (radius, radius))


class EntryTests(TestCase):
    def test_through_box_without_a_landing(self):
        path = [(-1.0, 0.4), (2.0, 0.4)]
        self.assertEqual(trace([path, path]), ({(0, 1)}, False))
        self.assertEqual(trace([path[::-1]]), ({(0, -1)}, False))
        self.assertEqual(trace([[(-1.0, 0.4), (0.5, 0.4), (0.5, 1.3)]]), ({(1, 1)}, False))
        self.assertEqual(
            trace([[(-1.0, 0.4), (0.5, 0.4), (0.5, 0.1), (0.5, -1)]]), ({(1, -1)}, False)
        )

    def test_corner_window_and_terminal(self):
        self.assertEqual(trace([[(-1.0, 1.0), (1.0, -1.0)]]), (set(), False))
        self.assertEqual(trace([[(-1.0, -1.0), (2.0, 2.0)]]), (set(), True))
        self.assertEqual(trace([[(-1.0, 0.4), (2.0, 0.4)]], radius=1.5), (set(), True))
        path = [(-1.0, 0.4), (0.5, 0.4), (2.0, 0.4), (3.0, 0.4)]
        self.assertEqual(trace([path], stop=1), (set(), True))
        self.assertEqual(trace([path], stop=2), ({(0, 1)}, False))
        self.assertEqual(
            trace([[(-2.0, 0.4), (-1.0, 0.4), (2.0, 0.4)]], stop=0), (set(), False)
        )

    def test_endpoint_does_not_veto_other_exits(self):
        good = [(-1.0, 0.4), (1.2, 0.4)]
        for x in (0.0, 0.5, 1.0):
            directions, unknown = trace([good, [(-1.0, 0.4), (x, 0.4)]])
            self.assertEqual(directions, {(0, 1)})
            self.assertTrue(unknown)
            row = face_row((0, 0), (0, 1), 1, 1, [LIVE, None], 0.9)
            self.assertIs(adjust(row, [(1, directions, unknown)], 0.9), row)

    def test_conditional_law_and_discount(self):
        a, b = (0, 0), (1, 0)
        row = face_row(a, b, 0, 1, [LIVE, None], 0.9)
        for exit_face, expected in [((0, 1), 2 / 3), ((1, 1), 1 / 3)]:
            changed = adjust(row, [(1, {exit_face}, False)], 0.9)
            self.assertAlmostEqual(changed.prob[(move(a, b), 1)], expected)
            self.assertAlmostEqual(changed.coefficient[move(a, b)], 0.9 * expected)
            self.assertAlmostEqual(changed.prob[(DEAD, 1)], 1 - expected)
            self.assertAlmostEqual(sum(changed.prob.values()), 1)
            self.assertEqual(changed.samples, 2)
            self.assertEqual(changed.prob, changed.validation)
        self.assertEqual(row.prob[(DEAD, 1)], 0.5)
        for label in (GOAL, FAIL):
            mixed = face_row(a, b, 0, 1, [LIVE, label], 0.9)
            self.assertIs(adjust(mixed, [(1, {(0, 1)}, False)], 0.9), mixed)

    def test_incoming_mass_and_context_isolation(self):
        u = EntryPassage()
        exp = (1, 1)
        a, b, c, d = (0, 0), (1, 0), (2, 0), (1, -1)
        base = face_row(b, c, 0, 1, [LIVE, None], 0.9)
        u.rows_cache[b, exp] = [base]
        u.routes[a, b, exp] = [({(0, 1)}, False)]
        u.routes[d, b, exp] = [({(1, 1)}, False)]
        g = SimpleNamespace(points=[a, d])
        layer = SimpleNamespace(
            nodes=[1, 0],
            source=[0, 1],
            col=np.array([0, 0]),
            targets=[("unknown", b)],
            mass=[0.8],
            data=[0.2, 0.6],
        )
        p = SimpleNamespace(metrics=Counter(), layer_decay=0.9)
        for expect in (1.75 / 3, 1.25 / 3):
            new = u.admitted_rows(p, g, layer, b, exp)
            self.assertAlmostEqual(new[0].prob[(move(b, c), 1)], expect)
            self.assertIs(u.rows_at(p, b, exp)[0], base)
            layer.data.reverse()
        self.assertEqual(p.metrics, Counter(entry_up=1, entry_down=1))

    def test_partial_goal_no_longer_absorbs_a_coarse_graph(self):
        old = flight229.make(226107, "middle")
        new = flight230.make(226107, "middle")
        x = new.boundary.env.s.copy()
        x[:3] = new.boundary.env.goal
        exp = (2, 2, 2) + (0,) * 9
        cell = new.boundary.point(new.boundary.register(x))
        point = tuple(v >> k for v, k in zip(cell, exp, strict=True))
        self.assertEqual(old.regions.view(exp).anchor(point), 1)
        self.assertIsNone(new.regions.view(exp).anchor(point))
        self.assertEqual(new.regions.read(x), 1)


class ExecutionTests(TestCase):
    def example(self):
        actions = [(0.0,), (1.0,)]
        rows = [SimpleNamespace(action=a, stopped=bool(i)) for i, a in enumerate(actions)]
        g = SimpleNamespace(root=0, rows=[rows])
        env = SimpleNamespace(
            limit=2, steps=0, feat=lambda x: x, event=lambda x: int(x[0] == 3)
        )
        sim = SimpleNamespace(env=env, event=lambda h: 0, state=lambda h: np.array([h], float))
        p = SimpleNamespace(
            actions=actions,
            partial_controls=(),
            boundary=sim,
            metrics=Counter(),
            c=SimpleNamespace(depth=24),
            review_horizon=5,
            review_weight=0.06,
            plan_root=0,
            root_predictions=dict(zip(actions, [1, 2], strict=True)),
            increment=SimpleNamespace(targets={(2, actions[0]): 3}),
            row_cache={},
            layer_decay=0.9,
            window=SimpleNamespace(contains=lambda state: True),
            remaining_calls=lambda env: 1,
        )
        return p, g

    def test_same_cell_real_motion_and_exact_reuse(self):
        p, g = self.example()

        def predict(states, controls):
            self.assertEqual(controls, [(0.0,)])
            np.testing.assert_array_equal(states, [[1.0]])
            return np.array([[1.5]])

        p.boundary.env.predict_many = predict
        pick, report = review(p, g, [1.0, -1.0], 0)
        self.assertEqual(pick, 1)
        self.assertEqual(report["calls"], 1)
        self.assertAlmostEqual(report["witness"], 0.81)
        self.assertEqual(p.metrics["stopped_chosen"], 1)
        self.assertEqual(p.metrics["review_reused"], 1)

    def test_no_partial_batch_or_time_beyond_deadline(self):
        p, g = self.example()
        with patch("namp.progress.merit", return_value=-1.0):
            p.remaining_calls = lambda env: 0
            self.assertEqual(review(p, g, [1.0, -1.0], 0)[0], 0)
            p.remaining_calls = lambda env: 20
            p.boundary.env.steps = 1
            self.assertEqual(review(p, g, [1.0, -1.0], 0)[0], 0)
        self.assertFalse(p.metrics["review_reused"])
        self.assertFalse(p.metrics["review_calls"])

    def test_terminal_priority_even_if_outside_planning_window(self):
        p, g = self.example()
        p.window.contains = lambda x: False
        p.boundary.event = lambda h: 1 if h == 2 else -1
        self.assertEqual(review(p, g, [1.0, -1.0], 0)[0], 1)
        self.assertEqual(p.metrics["avoided_failure"], 1)

    def test_integration_budget_and_state(self):
        p = flight230.make(226107, "still", budget=flight226.Budget(depth=4))
        env = p.boundary.env
        env.begin()
        x, w = env.s.copy(), env.wind.copy()
        d = p.plan()
        self.assertEqual(len(set(p.partial_controls)), 10)
        self.assertTrue(all(max(map(abs, a)) <= 1 for a in p.partial_controls))
        self.assertEqual(p.metrics["partial_controls"], 10)
        self.assertGreater(p.metrics["entry_draws"], 0)
        self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[k + "_calls"] for k in ("fine", "continuous", "review", "face")),
        )
        self.assertEqual(env.calls - 57, p.metrics["oracle_samples"])
        self.assertLessEqual(p.metrics["review_calls"] + p.metrics["review_reused"], 3 * 28)
        self.assertLessEqual(p.metrics["refinement_calls"], 32)
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, w)
        p.execute(d)
        self.assertEqual(env.steps, 1)

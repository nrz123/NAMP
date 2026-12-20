"""独立小例检查逆向分解、同格写入与三种可行性。"""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.horizon_paths import CODES, ENV, advance, snap
from benchmarks.reverse_audit import candidate as evaluate
from benchmarks.reverse_audit import cells, reference, viable, witness
from experiments.reverse_audit import candidate, combine
from namp.coordinates import FineFrame
from namp.graph import FAIL


class ReverseTest(unittest.TestCase):
    def test_credit_and_missing(self):
        graph = SimpleNamespace(resolve=lambda i, lab: ("unknown", (2,)))
        edge = (("delta", (1,)), 1)
        law = {edge: 0.75, (FAIL, 1): 0.25}
        row = SimpleNamespace(
            cost=0.02,
            prob=law,
            validation=law,
            rewards={edge: 0.01},
            validation_rewards={edge: 0.01},
        )
        cache = {(2,): (np.array([0.0, 0.0, 0.0, 0.1, 0.2]), {(2,): 0.5})}
        v, co = candidate(graph, 0, row, cache, 0.8)
        np.testing.assert_allclose(v, [0.01, -0.02, -0.2, 0.06, 0.12])
        self.assertAlmostEqual(co[(2,)], 0.3)
        v, _ = candidate(graph, 0, row, {}, 0.8)
        self.assertAlmostEqual(sum(v), -0.21)
        x, m = combine([(0.5, (v, co)), (0.5, (v, co))])
        self.assertEqual(m, co)
        np.testing.assert_allclose(x, v)

    def test_zero_tape_equals_nominal(self):
        tape = (0,) * ENV.limit
        late = reference()[2]
        legal = viable(tape)
        for s in ((-1, -1, 8), (0, 0, 0), (-11, 1, 13), (9, 4, 22)):
            self.assertEqual(
                legal.get(s, ()),
                tuple(a for a, d in zip(CODES, late[s], strict=True) if d is None),
            )

    def test_alternative_has_real_witness(self):
        tape = tuple(map(int, ENV.noise))
        s = (0, 0, 0)
        path = witness(s, tape)
        self.assertEqual(len(path), ENV.limit)
        for a, z in zip(path, tape, strict=True):
            s = advance(s, a, z)
            self.assertFalse(ENV.event(s))

    def test_shared_value_correction_uses_physical_successor(self):
        h, origin = (6.0, 0.25, 0.25), (-11.0, -4.0, 0.0)
        frame = FineFrame(h, origin)
        s = (-1, -1, 8)
        y = advance(s, 1)
        src = (-1, 0, 9)
        point = snap(frame, y)
        self.assertEqual(point, snap(frame, src))
        r = dict(
            action=0.5,
            q=0.097,
            score=0.097,
            std=0,
            missing=0,
            parts=[0, 0, 0, 0.097, 0],
            writers=[[point, 0.97, 0.1, 8, 1, src]],
        )
        states = cells(h, origin, 8)[snap(frame, s)]
        v = evaluate(r, s, states, frame, "C")
        nom = reference()[0]
        self.assertEqual(v["different"], 1)
        self.assertAlmostEqual(v["correction"], 0.97 * (max(nom[y]) - max(nom[src])))
        r["writers"][0][-1] = y
        self.assertEqual(evaluate(r, s, states, frame, "C")["correction"], 0)

    def test_terminal_is_not_unassigned(self):
        from experiments.reverse_history import trace_row

        g = SimpleNamespace(dead=lambda i: i == 1, resolve=lambda i, label: ("unknown", (3,)))
        law = {(("delta", (1,)), 1): 1.0}
        r = SimpleNamespace(cost=0.0, prob=law, validation=law, rewards={})
        self.assertEqual(trace_row(r, g, 0, {}, 0.97, 22, 24)[3], 1.0)
        self.assertEqual(trace_row(r, g, 0, {}, 0.97, 23, 24)[5], 1.0)
        self.assertEqual(trace_row(r, g, 1, {}, 0.97, 24, 24)[5], 1.0)
        r.prob = r.validation = {(FAIL, 1): 1.0}
        self.assertEqual(trace_row(r, g, 0, {}, 0.97, 23, 24)[2], -0.97)

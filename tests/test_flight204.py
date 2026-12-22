"""Control invariants, the A-A-C example and the two physical clocks."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight204 import weights
from benchmarks.flight204_motion import compress, projected, trace
from benchmarks.flight204_span import map_word
from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight203_feasible import TEST as PREVIOUS
from experiments.flight204 import ROOT, TEST, TRAIN, imported, training_tasks
from experiments.flight204_run import suppress
from experiments.hover180 import read
from namp.abstraction import abstract_model, drop_self_loops
from namp.coordinates import FineFrame
from namp.diffusion import diffuse
from namp.graph import DEAD, FAIL, LawRow, LawView, move
from namp.training import _summary
from scenarios.flight203 import TASKS


def pt(i):
    return (i,) + (0,) * 11


def law(i):
    distribution = {(move(pt(i), pt(i + 1)), 1): 1.0}
    return LawRow(0, distribution, distribution, frozenset())


class Compression(TestCase):
    def test_linear_law_projects_and_continues(self):
        # A controlled geometry test, independent of flight performance.
        p = setup(Limited(TEST.start, "forward"))
        p.boundary.frame = FineFrame([0.1] * 12, [0] * 12)
        p.regions.start_queries()
        p.memory.begin()
        p.increment = p.updates_factory()
        p.increment.begin()
        points = tuple(pt(i) for i in range(1, 11))
        low = LawView(pt(0), points, tuple(law(i) for i in range(1, 11)), 0)
        g = abstract_model(p, low, pt(1))
        z = diffuse(p, g)
        actual = [g.points[k] for level in z["paths"] for k in level]
        self.assertEqual(actual, [pt(i) for i in range(1, 10)])
        self.assertEqual(sum(not group for group in g.groups), 4)
        self.assertEqual(g.rows[0][0].prob, {(DEAD, 1): 1.0})
        self.assertEqual(g.rows[0][0].cost, 0)
        self.assertEqual(z["selected"][0], 1)
        self.assertEqual(z["events"][("unknown", pt(10))], 1)
        fine = list(points) + [pt(11)]
        self.assertEqual(
            compress(map_word(fine, [pt(0), pt(1)])), [(2 * j, pt(j + 1)) for j in range(1, 6)]
        )

    def test_reentry_is_not_in_cell_dwell(self):
        self.assertEqual(compress([1, 1, 2, 1, 1, 1, 4]), [(2, 2), (3, 1), (6, 4)])
        self.assertEqual(compress([1, 1, 1]), [])

    def test_one_axis_stays_while_other_moves(self):
        a = dict(exp=[[0, 0]], root=[1, 1], modal=[([2, 2], 0), ([3, 3], 0)])
        b = dict(exp=[[0, 0], [1, 0]], root=[1, 1], modal=[], root_code=0)
        r = projected(a, b, 0)
        self.assertEqual((r["same_axis"], r["loops"], r["aac"]), (1, 0, 0))
        b.update(exp=[[0, 0], [1, 1]], root_code=-1)
        r = projected(a, b, 0)
        self.assertEqual((r["aac"], r["loops"], r["blocked_aac"]), (1, 1, 1))
        b.update(modal=[([2, 2], -1)], root_code=0)
        r = projected(a, b, 0)
        self.assertEqual((r["match"], r["live_match"]), (1, 0))

    def test_dwell_and_failed_exit(self):
        env = SimpleNamespace(
            s=np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0]),
            limit=6,
            wind=np.zeros((6, 3)),
            transition=lambda s, a: s + np.array([a] + [0] * 8),
            event=lambda s: 0,
        )
        frame = FineFrame([1] * 9, [0] * 9)

        def edge(y):
            return ([y] + [0] * 8, 0, 1, 1, False)

        p = dict(
            exp=[[0] * 9, [1] + [0] * 8], root=[1] + [0] * 8, modal=[edge(2), edge(3), edge(9)]
        )
        out = trace(env, frame, p)
        self.assertEqual(
            (out["strict_steps"], out["matched_edges"], out["equivalent"]), (0, 2, 4)
        )
        self.assertEqual(out["delayed"], 2)

    def test_mask_preserves_mixed_probability_and_all_stop(self):
        same = move(pt(0), pt(0))
        step = move(pt(0), pt(1))
        mixed = drop_self_loops({(same, 1): 0.6, (step, 1): 0.4})
        self.assertEqual(mixed, {(DEAD, 1): 0.6, (step, 1): 0.4})
        zero = SimpleNamespace(prob={(DEAD, 1): 1}, cost=0.0)
        terminal = SimpleNamespace(prob={(FAIL, 1): 1})
        g = SimpleNamespace(
            rows=[[zero, terminal], [zero, zero], [zero, SimpleNamespace(prob=mixed)]],
            b=np.array([[0.0, -0.9], [0.0, 0.0], [0.0, -0.4]]),
            _selection=(1, 2),
            _best={0: 0, 1: 0, 2: 0},
        )
        suppress(g)
        np.testing.assert_equal(g.b, [[-np.inf, -0.9], [0.0, 0.0], [-np.inf, -0.4]])
        self.assertIsNone(g._selection)
        self.assertEqual(g._best, {1: 0})
        g.rows[0][1] = zero
        suppress(g)
        np.testing.assert_equal(g.b[0], [0.0, 0.0])


class Protocol(TestCase):
    def test_training_is_disjoint_and_continuous(self):
        self.assertFalse(set(TEST) & set(PREVIOUS))
        for g in TRAIN:
            self.assertFalse(set(TRAIN[g]) & set(TEST))
            self.assertEqual(Counter(t for c, t in training_tasks(g)), dict.fromkeys(TASKS, 5))
            log = read(ROOT / g / "training.json.gz")
            state, summary = imported(g)
            self.assertEqual(summary, _summary(state))
            self.assertEqual(log["episodes"][0]["info"]["before"], summary)
            self.assertEqual(
                log["episodes"][-1]["info"]["after"],
                _summary(read(ROOT / g / "learned.json.gz")),
            )

    def test_bootstrap_retains_both_streams(self):
        counts = weights()
        self.assertEqual(counts.shape, (10001, 64))
        for first in (0, 1):
            np.testing.assert_equal(counts[:, first::2].sum(1), 32)

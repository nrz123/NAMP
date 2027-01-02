"""Partial evidence, fixed draws and independent full-flight evaluation."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight245 import SEEDS as PREVIOUS
from benchmarks.flight245 import STRESS as PREVIOUS_STRESS
from benchmarks.flight246 import ARMS, SEEDS, STRESS, Measured, cases
from experiments.flight246 import make
from namp.demand import Block, DemandReview, combine_vote, witnessed
from namp.graph import DEAD, FAIL, GOAL, move
from namp.interface import LIVE, face_row
from namp.passage import classify


class Votes:
    def __init__(self, ballots):
        self.labels = ballots
        self.probes = {c: (np.zeros((1, 2, 1)), np.zeros((1, 1))) for c in (0, 1)}
        self.examined = []

    def edge_votes(self, p, exp, faces):
        for i, sign, dest, cells in faces:
            self.examined.append(dest)
            yield i, sign, dest, self.labels[dest]


A, B, C = (1, 0), (0, 1), (-1, 0)
FACES = [(0, 1, A, (0, 1)), (1, 1, B, (0, 1)), (0, -1, C, (0, 1))]


def sample(first, last):
    p = SimpleNamespace(metrics=Counter(), layer_decay=0.9)
    u = DemandReview()
    u.prefix, u.suffix_block = Votes(first), Votes(last)
    u.order_faces = lambda *args: (FACES, 2)
    u.exploring = lambda *args: False
    rows = u.initial_faces(p, (0, 0), (1, 1), FACES)
    return u, p, rows


class DemandTests(TestCase):
    def test_isolated_starts(self):
        starts = set()
        self.assertTrue(set(SEEDS).isdisjoint(STRESS))
        self.assertFalse((set(SEEDS) | set(STRESS)) & (set(PREVIOUS) | set(PREVIOUS_STRESS)))
        for i in range(8):
            for scene, _, seed, task, order in cases(i):
                self.assertCountEqual(order, ARMS)
                self.assertEqual((seed - 1) % 2, i % 2)
                self.assertNotIn((scene, seed, task), starts)
                starts.add((scene, seed, task))
        self.assertEqual(len(starts), 512)

    def test_only_complete_positive_witnesses_stop_early(self):
        self.assertFalse(witnessed([]))
        self.assertFalse(witnessed([LIVE, FAIL]))
        u, p, rows = sample({A: [LIVE, LIVE], B: [LIVE, None]}, {})
        self.assertEqual([r.action for r in rows], [("face", 0, 1, 2, 2)])
        self.assertEqual(u.suffix_block.examined, [])
        self.assertEqual(len(u.checked), 1)
        self.assertEqual(p.metrics["unresolved_faces"], 1)
        self.assertEqual(p.metrics["faces_deferred"], 1)
        self.assertIs(u.entry_paths(((0, 0), A, (1, 1)), 0), u.prefix.probes[0])

    def test_partial_goal_must_be_completed(self):
        u, _, rows = sample(
            {A: [LIVE, LIVE], B: [GOAL, None]}, {A: [None, FAIL], B: [LIVE, None]}
        )
        self.assertEqual(u.suffix_block.examined, [A, B])
        self.assertEqual(rows[1].prob[(move((0, 0), B, GOAL), 1)], 0.5)
        self.assertEqual(rows[1].prob[(DEAD, 1)], 0.5)
        self.assertEqual(len(u.probes[0][0]), 2)

    def test_fallback_keeps_one_vote_per_source(self):
        none = dict.fromkeys((A, B, C), [None, None])
        u, p, rows = sample(none, none | {C: [None, LIVE]})
        self.assertEqual(u.suffix_block.examined, [A, B, C])
        self.assertEqual(p.metrics["face_fallbacks"], 1)
        self.assertEqual(rows[0].action, ("face", 0, -1, 1, 2))

    def test_merged_labels_match_all_controls_in_one_batch(self):
        rng = np.random.default_rng(42)
        paths = rng.normal(size=(256, 9, 7, 3))
        events = rng.choice([-1, 0, 1], size=(256, 9, 6), p=[0.1, 0.8, 0.1])
        # Include all four outcomes even when nine simultaneous controls
        # make a random failure-only batch extremely unlikely.
        paths[:4] = 0.0
        events[:4] = 0
        paths[0, :, :, 0] = 1.5
        events[1, :, 0] = -1
        events[2, -1, 0] = 1
        bounds = np.ones((256, 3))

        def evaluate(s):
            return classify(
                paths[:, s], events[:, s], -bounds, bounds, np.zeros(3), np.ones(3) * 2
            )[0]

        merged = [
            combine_vote(a, b) for a, b in zip(evaluate(slice(2)), evaluate(slice(2, None)))
        ]
        self.assertEqual(merged, evaluate(slice(None)))
        self.assertEqual(set(merged), {LIVE, FAIL, GOAL, None})

    def test_cache_keys_and_conditioning(self):
        p = SimpleNamespace(sample_banks={}, metrics=Counter(), layer_decay=0.9)
        x, y = ((0.0,),), ((1.0,),)
        self.assertIs(Block(p, x).store, Block(p, x).store)
        self.assertIsNot(Block(p, x).store, Block(p, y).store)
        rows = [face_row((0, 0), A, 0, 1, [None, LIVE], 0.9)]
        u = DemandReview()
        yes = [(1.0, frozenset({(0, 1)}), False)]
        no = [(1.0, frozenset({(1, 1)}), False)]
        a = u.condition(p, rows, yes)
        self.assertIs(u.condition(p, rows, yes), a)
        b = u.condition(p, rows, no)
        self.assertNotEqual(a[0].prob, b[0].prob)
        self.assertEqual(rows[0].prob[(DEAD, 1)], 0.5)

    def test_full_planner(self):
        env = dict(courses())["slot-1"](250103, "still")
        p = make(250103, env, "R246", Measured)
        self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
        self.assertEqual(p.C.embed.in_features, 15)
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertIs(p.fixed_draws, p.window.draw_pairs)
        self.assertTrue(p.fixed_draws)
        self.assertGreater(p.metrics["face_batches"], 0)
        self.assertGreater(p.metrics["faces_deferred"], 0)
        self.assertGreater(p.metrics["row_hits"], 0)
        self.assertEqual(
            p.metrics["examined_faces"], p.metrics["interfaces"] + p.metrics["unresolved_faces"]
        )

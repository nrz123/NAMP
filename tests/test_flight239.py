"""Region-conditional feedback and matched controls."""

import json
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight238_holdout import Exact
from benchmarks.flight239 import cases, trace
from experiments.flight239 import make
from namp.deadline import Departure
from namp.domain import Box
from namp.group_values import Pair
from namp.region_routes import Launch, shortlist


def interval(x):
    return Box((x,), (x + 1,), (x + 0.5,), 1, (2,))


class RegionRouteTests(TestCase):
    def test_equal_values_have_no_effect_and_unreachable_is_excluded(self):
        args = (
            [[0.5], [1.5], [2.5], [8.0]],
            [1.0],
            [1, 0, 0, 100],
            [-1] * 4,
            [interval(x) for x in range(3)],
        )
        geom = shortlist(*args, [-1, -1, 1], False)
        self.assertEqual(geom, [(0, 0), (1, 1)])
        self.assertEqual(shortlist(*args, [1] * 3, True), geom)
        self.assertIn((2, 2), shortlist(*args, [-1, -1, 1], True))

    def test_reserve_directions(self):
        selected = shortlist(
            np.zeros((8, 1)), [1], list(range(8)), [-1] * 3 + [1] * 5, [interval(0)], [0], True
        )
        self.assertEqual([i for i, _ in selected], [2, 1, 7, 6])

    def test_first_action_and_closed_loop_tail(self):
        env = dict(courses())["slot-1"](251104, "forward")
        p = make(env.seed, env, "geometry", Exact)
        f = Launch(tuple(p.actions[0]), Departure(8, 1, 3, 1, 0.72))
        self.assertEqual(f.remaining, 9)
        self.assertEqual(f.action(p.guidance, env.s), f.first)
        for i in range(1, 9):
            self.assertEqual(
                f.action(p.guidance, env.s, i), f.advance().action(p.guidance, env.s, i - 1)
            )
        with self.assertRaises(IndexError):
            f.action(p.guidance, env.s, 9)

    def test_only_live_coarse_boxes_and_fused_values(self):
        env = dict(courses())["window+1"](250101, "still")
        p = make(env.seed, env, "value", Exact)
        field = p.regions
        origin = (0,) * p.d
        scale = (1, *origin[1:])
        v = field.view(scale)
        pair = Pair(-0.2, 0.9, 0.1)
        v.write_layer([(origin, 0, pair)], 0.5)
        field.view(origin).write_layer([(origin, 1, pair)], 0.5)
        self.assertEqual(field.hints, {})
        v.write_layer([(origin, 1, pair)], 0.5)
        v.write_layer([(origin, 1, Pair(-0.4, 0.2, 0.2))], 0.5)
        box = v.boxes(origin)[0]
        self.assertEqual(field.hints, {box: field.banks[0].records[box]})
        self.assertNotEqual(field.hints[box], pair)

    def test_coverage_is_joint_half_open_and_ordered(self):
        box = Box((0,) * 4, (1,) * 4, (0.5,) * 4, 1, (2,) * 4)
        path = [(0, 0, 0, 1), (1, 0, 0, 0), (0, 0, 0, 0)]
        digest, record = trace(
            dict(pool=([], [box], [0.2], [path]), selected=[(0, 0, 0.2, True, box, path)])
        )
        self.assertEqual(len(digest), 64)
        self.assertEqual(json.loads(record)["selected"][0][-2:], [3, 1])

    def test_splits(self):
        unique = {
            (scene, seed, task) for i in range(4) for _, scene, _, seed, _, task in cases(i)
        }
        self.assertEqual(len(unique), 320)

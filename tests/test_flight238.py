"""R238 paired decision and fixed-grid equivalence checks."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight237 import designs
from benchmarks.flight238 import Capture, courses, encode
from experiments import flight236, flight238
from namp.continuity import Trial
from namp.fixed_grid import Window
from namp.group_values import Pair
from namp.joint_fast import NeighborWindow


class MatchedTests(TestCase):
    def test_same_faces_near_clipped_bounds_and_disks(self):
        env = dict(designs())["slot-1"](250103, "still")
        p = flight238.make(env.seed, env, "optimized", Capture)
        original, fast = Window(p), NeighborWindow(p)
        rng = np.random.default_rng(42)
        for _ in range(90):
            exp = tuple(map(int, rng.integers(0, original.limits + 1)))
            point = list(original.project(p.boundary.point(p.boundary.root()), exp))
            i = int(rng.integers(p.d))
            if i in original.fine_ranges:
                point[i] = original.fine_ranges[i][rng.integers(2)] >> exp[i]
                if exp[i] >= original.grid.axes[i]:
                    point[i] = 0
            else:
                point[i] += int(rng.integers(-6, 7))
            v = p.regions.view(exp)
            self.assertEqual(
                list(original.faces(tuple(point), exp, v)),
                list(fast.faces(tuple(point), exp, v)),
            )

    def test_coarse_writes_reach_only_live_bank(self):
        env = dict(designs())["window+1"](250101, "still")
        p = flight238.make(env.seed, env, "optimized", Capture)
        field = p.regions
        point = (0,) * p.d
        scale = (1,) + point[1:]
        coarse = field.view(scale)
        local = field.local.view(point)
        before = local.vector(point)
        coarse.write_layer([(point, 1.0, Pair(-0.15, 0.83, 0.3))], 0.5)
        self.assertEqual(local.vector(point), before)
        self.assertEqual(field.view(point).provenance(point), "inherited")
        self.assertNotEqual(field.view(point).vector(point), before)
        self.assertEqual(field.local.revision, 0)
        self.assertEqual(field.revision, 1)

    def test_intervention_can_reverse_selection_on_the_same_trials(self):
        inc = flight238.Matched()
        opts = [Trial(i, 4, "ranked") for i in range(2)]
        for t in opts:
            t.path = [(1,)] * 4
            t.clearance = 0.1
        inc.local_q = lambda i: 1 - i
        for local in (True, False):
            p = SimpleNamespace(
                metrics=Counter(),
                use_local=local,
                comparison={},
                guidance=SimpleNamespace(margin=lambda _: 0.1),
                review_weight=0.06,
            )
            winner = inc.select_approach(p, opts, lambda i: i, {})
            self.assertEqual(winner.index, int(not local))
            self.assertEqual(p.comparison["full_index"], 1)
            self.assertEqual(p.comparison["local_index"], 0)
            self.assertEqual(p.metrics["approach_choice"], 1)

    def test_unchanged_complete_decision_and_identical_candidate_sets(self):
        records = []
        for arm in (None, *flight238.ARMS):
            seed = 250103
            env = dict(designs())["slot-1"](seed, "still")
            p = (
                flight236.make(seed, env, Capture, guarded=True)
                if arm is None
                else flight238.make(seed, env, arm, Capture)
            )
            p.fine, p.coarse, p.span = [], [], 0.0
            env.begin()
            d = p.plan()
            self.assertTrue(d.passes and p.coarse and d.credits)
            records.append((env.calls, d.action, d.candidates, d.passes, encode(p.comparison)))
        self.assertEqual(records[0][:4], records[1][:4])
        self.assertEqual(records[1], records[2])
        self.assertEqual(records[2][-1], records[3][-1])
        self.assertEqual(records[2][0], records[3][0])

    def test_wind_only_changes_the_disturbance(self):
        a, b = [dict(courses())[key](251101, "forward") for key in ("slot-1", "gust-1")]
        np.testing.assert_array_equal(a.s, b.s)
        np.testing.assert_array_equal(a.centers, b.centers)
        np.testing.assert_array_equal(3 * a.wind, b.wind)

"""独立覆盖 R166 的预算门限、格内积分、物理前缀和安全证据。"""

import unittest

from benchmarks.horizon_paths import ENV, advance, distribution, horizon, safe_suffix
from experiments.horizon_audit import CFG, Buffer, Exhausted, Meter, config
from namp.coordinates import FineFrame


class TestHorizonAudit(unittest.TestCase):
    def test_limit_before_call(self):
        env = Meter(166101)
        env.limit_calls = 1
        self.assertEqual(env.training_identity(), Buffer(166101).training_identity())
        env.predict(env.s, [0])
        with self.assertRaises(Exhausted):
            env.predict(env.s, [0])
        self.assertEqual(env.calls, 1)
        self.assertIs(config("precision"), CFG)
        self.assertEqual(config("depth").depth, 24)
        self.assertEqual(config("points").budget_cap, 20)

    def test_cell_rounding_and_boundary(self):
        frame = FineFrame([2, 0.5, 0.5], [0, 0, 0])
        law, w = distribution(frame, (0, 0, 7), 0)
        self.assertAlmostEqual(w, 0)
        self.assertAlmostEqual(law[(-1, 0, 8)], 0.5)
        self.assertAlmostEqual(law[(-2, 0, 8)], 0.25)
        self.assertAlmostEqual(law[(0, 0, 8)], 0.25)
        law, w = distribution(frame, (12, 0, 7), 0)
        self.assertAlmostEqual(w, 0.5)
        self.assertAlmostEqual(law[None], 0.5)

    def test_replay_rejects_bad_target_and_wrong_event(self):
        frame = FineFrame([1, 1, 1], [0, 0, 0])
        graph = dict(
            points=[[0, 0, 7], [-1, 0, 8]],
            origin=[0, 0],
            exp=[0, 0, 0],
            root=0,
            fail=0,
            rows=[[0, 1, 0, 0, [[[-1, 0, 8], 0, 1.0]]], [1, 2, 0, 0, [[[-1, 0, 9], 0, 1.0]]]],
        )
        s = (0, 0, 7)
        self.assertEqual(horizon([graph], frame, s)["direct"], 2)
        graph["rows"][1][-1][0][1] = -1
        self.assertEqual(horizon([graph], frame, s)["direct"], 1)
        graph["rows"][0][-1][0][0] = [0, 0, 8]
        self.assertEqual(horizon([graph], frame, s)["direct"], 0)

    def test_safe_witness(self):
        s = (0, 0, 7)
        self.assertIsNone(safe_suffix(s, -2))
        seq = safe_suffix(s, 2)
        self.assertEqual(seq[0], 2)
        for a in seq:
            s = advance(s, a)
            self.assertFalse(ENV.event(s))
        self.assertEqual(s[2], ENV.limit)

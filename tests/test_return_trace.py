"""独立小例核对 R163 的时间顺序、参考量纲和档位去重。"""

import unittest
from dataclasses import asdict

import numpy as np

from benchmarks.return_trace import commands, error, nominal, optimal, winner
from experiments.return_trace import CASES, CFG, PRIOR, checkpoint, read
from scenarios.shocks import Buffer


class ReturnTraceTests(unittest.TestCase):
    def test_duplicates_and_ties(self):
        ref = np.array([0.5, 0.5, 0.1])
        ids = [0, 1, 1, 2]
        q = [0.2, 0.1, 0.4, 0.47]
        self.assertAlmostEqual(error(ref, ids, q), -0.1)
        self.assertIsNone(error(ref, [2], [0.2]))
        self.assertTrue(optimal(ref, 1))
        self.assertEqual(winner({"q": q}, "q", ids), 2)

    def test_nominal_last_two(self):
        v = nominal()
        env = Buffer(0)
        for x, y in [(0, 0), (-11, -1), (11, 1)]:
            for j, a in enumerate(env.actions):
                s = env.transition((x, y, 22), a)
                value = env.event(s)
                if not value:
                    ends = [env.transition(s, b) for b in env.actions]
                    value = env.waypoint_reward(s) + env.gamma * max(
                        env.event(z) or env.waypoint_reward(z) for z in ends
                    )
                self.assertAlmostEqual(v[x, y, 22][j], env.gamma * value)

    def test_frozen_sources(self):
        self.assertEqual(asdict(CFG), read(PRIOR / "config.json.gz"))
        a, b = [read(checkpoint(g)) for g in "ab"]
        self.assertNotEqual(a["weights"], b["weights"])
        self.assertTrue(a["tree"] and b["tree"])
        self.assertEqual(len(CASES), 32)

    def test_quantization(self):
        env = Buffer(0)
        self.assertEqual(
            commands(env, [[0], [0.25], [-0.25], [0.75], [-0.75]]), [0, 0, 0, 2, 1]
        )

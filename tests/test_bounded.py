"""R151 的数值界、旧存档迁入、短窗口以及真实执行复核。"""

import unittest
from collections import Counter
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from namp import Config
from namp.graph import Model, Row, move
from namp.policy import verify_execution

if find_spec("mujoco"):
    from experiments.bounded import OLD, REPLAY, SIGNED, STREAMS, TASKS, TEST, donor, transfer
    from experiments.diverse import CFG, read
    from scenarios.bounded import HIGH, LOW, SIGNED_HIGH, SIGNED_LOW


class CheckRoot(unittest.TestCase):
    def verify(self, events):
        # 三个动作，原选项优先。若其越界，先查剩余动作中 Q 最高的一个。
        law = {(move((0,), (1,)), 1): 1.0}
        rows = [Row((i,), law, {}, 0, {}, set(), {}) for i in range(3)]
        g = Model([[0]], [rows], (0,), [(0,)])
        g.store[(1,)] = 0
        env = SimpleNamespace(verify_immediate=True, calls=0, steps=0, limit=24)

        def transition(_, action):
            env.calls += 1
            return events[action[0]]

        sim = SimpleNamespace(
            env=env, event=lambda s: s, transition=Mock(side_effect=transition)
        )
        p = SimpleNamespace(
            boundary=sim, c=Config(verify_unknown=True), metrics=Counter(), plan_root=0
        )
        choice, log = verify_execution(p, g, 0, [0.4, 0.2, 0.3], 0)
        self.assertEqual(log["calls"], env.calls)
        self.assertEqual(env.steps, 0)
        self.assertEqual(g.store, {(1,): 0})
        self.assertEqual(p.metrics["immediate_changes"], int(choice != 0))
        self.assertEqual(p.metrics["all_failed_now"], int(max(events) < 0))
        return choice, env.calls

    def test_exact_one_step(self):
        self.assertEqual(self.verify([0, -1, -1]), (0, 1))
        self.assertEqual(self.verify([-1, 0, 0]), (2, 2))
        self.assertEqual(self.verify([-1, 0, -1]), (1, 3))
        self.assertEqual(self.verify([-1, -1, -1]), (0, 3))


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class ScaleTest(unittest.TestCase):
    def test_trajectory_separation(self):
        for (make,) in TASKS["a"].values():
            env = make(151008)
            g = env.gamma
            for low, high in [(LOW, HIGH), (SIGNED_LOW, SIGNED_HIGH)]:
                # 还可运行 n 步。最差的安全轨迹计入最大细层行为成本。
                for n in range(1, env.limit + 1):
                    safe = sum(
                        low * g**j - CFG.effect * (1 - g) * g ** (j - 1)
                        for j in range(1, n + 1)
                    )
                    failed = max(
                        sum(high * g**j for j in range(1, k)) - g**k for k in range(1, n + 1)
                    )
                    self.assertGreater(safe, failed)

    def test_reward_bounds_and_short_horizon(self):
        for task in OLD:
            old = OLD[task][0](151007)
            for funcs, low, high in [
                (TASKS["a"], LOW, HIGH),
                (SIGNED, SIGNED_LOW, SIGNED_HIGH),
            ]:
                env = funcs[task][0](151007)
                self.assertEqual(env.look, 6)
                for t in range(env.period):
                    s = env.s.copy()
                    s[2] = t
                    np.testing.assert_array_equal(env.feat(s), old.feat(s))
                    np.testing.assert_array_equal(env.envelope(s)[0], old.envelope(s)[0][:7])
                    self.assertTrue(low <= env.waypoint_reward(s) <= high)
                    s[0] = env.bounds[0][1] + 1
                    self.assertEqual(env.waypoint_reward(s), 0)
                    self.assertEqual(env.score(s), -1)

    def test_branch_continuity(self):
        groups = [TEST, REPLAY, *STREAMS.values()]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        for task in OLD:
            for stream in STREAMS:
                old = read(donor(task, stream))
                initial = transfer(task, stream)
                self.assertEqual(dict(initial, identity=old["identity"]), old)
                self.assertEqual(initial["identity"]["preview"], 6)
                self.assertTrue(initial["identity"]["verify_immediate"])

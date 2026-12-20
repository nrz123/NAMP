"""跨任务接口、物理边界和迁移存档完整性。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from benchmarks.diverse import baseline, result
    from experiments.diverse import TASKS, TEST, TRAIN, donor, read, transfer
    from scenarios.diverse import Arm, Balance, Battery, Climate, Inventory


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class DiverseTest(unittest.TestCase):
    def test_isolated_transfer(self):
        self.assertFalse(set(TEST) & set(TRAIN))
        for t, (make, _) in TASKS.items():
            state = transfer(t)
            old = read(donor(t))
            self.assertNotEqual(state["identity"], old["identity"])
            self.assertEqual(state["identity"]["task"], make.__name__)
            self.assertEqual(dict(state, identity=old["identity"]), old)

    def test_fresh_states_and_prediction(self):
        for make, _ in TASKS.values():
            for case in (*TEST, *TRAIN):
                env = make(case)
                s = env.s.copy()
                self.assertFalse(env.event(s))
                self.assertTrue(np.all(env.actions[0] == 0))
                for a in env.actions:
                    target = env.predict(s, a)
                    self.assertTrue(np.isfinite(target).all())
                    self.assertTrue(-1 <= env.score(target) <= 1)
                    self.assertTrue(0 <= env.waypoint_reward(target) <= 0.15)
                    np.testing.assert_array_equal(env.predict(s, a), target)
                np.testing.assert_array_equal(env.s, s)
                self.assertEqual(env.steps, 0)

    def test_goal_deadline_and_failure(self):
        e = Arm(1)
        self.assertEqual(e.event([0.45, 0.65, 0, 0]), 1)
        self.assertEqual(e.event([0.45, 0.65, 1, 1]), 0)
        self.assertEqual(e.event([2, 0.65, 0, 0]), -1)
        e.steps = e.limit
        self.assertEqual(result("arm", e), "timeout")
        self.assertEqual(Balance(1).event([0.50, 0]), -1)
        self.assertEqual(Climate(1).event([24.1, 21, 0]), -1)
        self.assertEqual(Battery(1).event([0.4, 1.51, 0]), -1)

    def test_delay_and_loss(self):
        e = Inventory(1)
        a, b = [e.transition([2, 1, 11], [u]) for u in (-1, 1)]
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[2], 0)
        self.assertLess(a[1], b[1])
        battery = Battery(2)
        s = battery.transition([0.5, 1, 0], [-1])
        self.assertLess(battery.transition(s, [1])[0], 0.5)

    def test_battery_witness(self):
        # 独立检查唯一没有任何在线组成功的初态。连续控制有解，五个代表动作不足。
        env = Battery(148115)
        initial = env.s[0]
        for u in [0, 0, 0.3, 0.3, 0.3, 0.3, 0.3, 0, 0, 0, -0.1, 0]:
            self.assertFalse(env.event(env.step([u])))
        self.assertEqual(env.steps, env.limit)
        # 从相位 11 开始，前两步最多在第一步充 0.4，随后五步至少各放 0.4。
        powers = [0.8 * a[0] for a in env.actions]
        upper = initial
        for t in (11, 0, 1, 2, 3, 4, 5):
            best = min(p for p in powers if 0 <= env.load(t) - p <= 1.50)
            upper -= 0.18 * (best / 0.93 if best > 0 else best * 0.93)
        self.assertLess(upper, 0.1)

    def test_all_baselines(self):
        for t, (make, _) in TASKS.items():
            for phase in ("zero", "greedy", "look3"):
                e = make(TEST.start)
                r = baseline(t, phase, TEST.start)
                for step in r["path"]:
                    self.assertFalse(e.event(e.s))
                    np.testing.assert_array_equal(e.step(step["action"]), step["state"])
                self.assertTrue(e.event(e.s) or e.steps == e.limit)
                if phase != "look3":
                    self.assertEqual(
                        r["calls"], 0 if phase == "zero" else e.steps * len(e.actions)
                    )

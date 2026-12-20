"""检查 R150 状态表示、未来余量与实际环境的一致性。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from benchmarks.preview import label_case, reserve_counts
    from experiments.diverse import read
    from experiments.preview import OLD, REPLAY, STREAMS, TASKS, TEST, donor, transfer


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class PreviewTest(unittest.TestCase):
    def test_isolation(self):
        groups = [*STREAMS.values(), TEST, REPLAY, range(150051, 150063)]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        for t, (make,) in TASKS.items():
            src = read(donor(t))
            state = transfer(t)
            self.assertEqual(state["identity"]["task"], make.__name__)
            self.assertEqual(dict(state, identity=src["identity"]), src)

    def test_coordinates_and_physics(self):
        for task, (make,) in TASKS.items():
            env = make(150052)
            old = OLD[task][0](150052)
            np.testing.assert_array_equal(env.s, old.s)
            self.assertEqual(env.amplitude, old.amplitude)
            for phase in range(env.period):
                s = env.s.copy()
                s[2] = phase
                z = env.feat(s)
                np.testing.assert_allclose(env.feature_to_state(z), s, atol=1e-10)
                y = s
                for _ in range(3):
                    y = old.predict(y, [0])
                self.assertAlmostEqual(z[0], y[0])
                for a in env.actions:
                    target = env.predict(s, a)
                    np.testing.assert_array_equal(target, old.predict(s, a))
                    self.assertEqual(env.event(target), old.event(target))
                self.assertEqual(env.steps, 0)

    def test_extreme_rollouts(self):
        for task, (make,) in TASKS.items():
            env = make(150053)
            for phase in range(env.period):
                s = env.s.copy()
                s[2] = phase
                trajectories = []
                for u in (-1, 1):
                    y = s
                    seq = [s[0]]
                    for _ in range(env.look):
                        y = env.predict(y, [u])
                        if task == "reserve":
                            # 电网达到上限后，超出界限的部分不能用于充电。
                            clipped = np.clip(y[1], *env.bounds[1])
                            y[0] += clipped - y[1]
                            y[1] = clipped
                        seq.append(y[0])
                    trajectories.append(seq)
                down, up = env.envelope(s)
                np.testing.assert_allclose(down, np.min(trajectories, axis=0), atol=1e-10)
                np.testing.assert_allclose(up, np.max(trajectories, axis=0), atol=1e-10)

    def test_events_have_priority(self):
        for (make,) in TASKS.values():
            env = make(150054)
            start = env.s.copy()
            self.assertLessEqual(env.waypoint_reward(start), 0.15)
            for axis, (_, high) in enumerate(env.bounds):
                s = start.copy()
                s[axis] = high + 1
                self.assertEqual(env.score(s), -1)
                self.assertEqual(env.waypoint_reward(s), 0)
            np.testing.assert_array_equal(start, env.s)

    def test_grid_and_continuous_can_disagree(self):
        # 供电功率和储能量都落在由初态决定的偏移格上，连续控制可以避开这个限制。
        label = label_case("reserve", 150104, "test")
        self.assertEqual((label["feasible"], label["grid_feasible"]), (1, 0))
        counts = reserve_counts(OLD["reserve"][0](150104))
        self.assertEqual(counts.index(0) + 1, 11)

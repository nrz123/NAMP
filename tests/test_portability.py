"""独立用线性规划复核储罐可达性，检查新任务沿用各自快照。"""

import unittest
from importlib.util import find_spec

import numpy as np
from scipy.optimize import linprog

if find_spec("mujoco"):
    from benchmarks.portability import CFG, TASKS, TEST, TRAIN, feasible, read
    from namp.planner import Planner
    from namp.training import _identity


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class PortabilityTest(unittest.TestCase):
    def test_identity(self):
        self.assertFalse(set(TEST) & set(TRAIN))
        for make, source in TASKS.values():
            p = Planner(make(TEST.start), CFG)
            self.assertEqual(_identity(p), read(source)["identity"])

    def test_tanks(self):
        for task, cap in (("peak", 3.4), ("dual", 2.6)):
            for case in TEST:
                env = TASKS[task][0](case)
                # 构造每步液位关于全部连续控制量的仿射映射。最后一个变量为安全余量。
                mat, rhs = [], []
                s = env.s
                for t in range(env.limit):
                    s = env.transition(s, [0.0])
                    for j, level in enumerate(s[:-1]):
                        a = np.zeros(env.limit + 1)
                        a[: t + 1] = 0.6 if j == 0 else -0.6
                        a[-1] = 1.0
                        b = -a
                        b[-1] = 1.0
                        mat.extend([a, b])
                        rhs.extend([cap - level, level])
                lp = linprog(
                    [0] * env.limit + [-1],
                    A_ub=mat,
                    b_ub=rhs,
                    bounds=[(-1, 1)] * env.limit + [(None, None)],
                )
                self.assertTrue(lp.success)
                self.assertEqual(feasible(task, case), int(lp.x[-1] > 1e-9))

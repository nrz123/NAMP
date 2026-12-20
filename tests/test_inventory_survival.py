"""用直接枚举检验库存安全概率和动作量化。"""

import unittest
from itertools import product

from benchmarks.endurance_inventory import action_index, survival
from scenarios.shocks import Buffer


class InventorySurvivalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = survival()

    def test_command_rounding(self):
        env = Buffer(1)
        for u in (-1, -0.75, -0.25, -0.1, 0.25, 0.6, 0.75, 0.9, 1):
            j = action_index(env, [u])
            for y in range(-4, 5):
                self.assertEqual(
                    env.advance(0, y, 9, u, 1), env.advance(0, y, 9, env.actions[j][0], 1)
                )

    def test_two_steps(self):
        # 当步调档会影响下一步库存，第二次调档不会改变第二步库存。
        env = Buffer(0)
        for x, y in product((-12, -10, 0, 10, 12), (-4, -2, 0, 2, 4)):
            for j, (u,) in enumerate(env.actions):
                safe = 0
                for a, b in product((-1, 0, 0, 0, 1), repeat=2):
                    s = (*env.advance(x, y, 22, u, a), 23)
                    end = (*env.advance(*s, 0, b), 24)
                    safe += int(not env.event(s) and not env.event(end))
                self.assertEqual(self.q[x, y, 22][j], safe)

    def test_peak_is_unavoidable_from_lower_boundary(self):
        self.assertEqual(max(self.q[-12, 4, 10]), 0)
        self.assertEqual(max(self.q[0, 0, 23]), 5)

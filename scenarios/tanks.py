"""储罐任务。相位、泵约束、终止事件和评分均由场景定义。"""

from math import pi, sin

import numpy as np

from namp import Environment


class Pump(Environment):
    actions = np.array([0.0, -1.0, 1.0, -0.5, 0.5])[:, None]

    def training_identity(self):
        """沿用 R131 储罐存档的字段，保持现有 C 与 PUCT 可直接接续。"""
        return dict(
            env=type(self).__name__, goal=self.goal, nuisance=None, geometry=None, exit_horizon=0
        )

    def transition(self, state, action):
        return self.next_state(*state, min(1.0, max(-1.0, float(action[0]))))


class PeakTank(Pump):
    """Second-stage stress test. Two full cycles, peak demand above pump capacity."""

    goal = 1.7
    limit = 16

    def initial(self, rng):
        return rng.uniform(0.55, 2.85), rng.uniform(0, 8)

    def next_state(self, x, t, u):
        return x + 0.6 * (1 + u) - (1 + sin(pi * t / 4)), (t + 1) % 8

    def event(self, s):
        return -int(not 0 < s[0] < 3.4)

    def score(self, s):
        return float(self.event(s) or (1 - abs(s[0] - 1.7) / 1.7))


class Dual(Pump):
    fixed_axes = (2,)
    fractional_queries = 0
    limit = 12
    goal = (1.3, 1.3)
    capacity = 2.6

    def initial(self, rng):
        if self.seed >= 324000:
            return (*rng.uniform(0.45, 0.65, size=2), float(rng.choice([2, 5])))
        return (*rng.uniform(0.5, 2.1, size=2), float(rng.integers(6)))

    @staticmethod
    def demand(t):
        i = int(t % 6)
        return (2.1 if i == 0 else 0.3, 2.1 if i == 3 else 0.3)

    def next_state(self, x, y, t, u):
        self.fractional_queries += int(t != round(t))
        a, b = self.demand(t)
        return x + 0.6 * (1 + u) - a, y + 0.6 * (1 - u) - b, (t + 1) % 6

    def event(self, s):
        return -int(not (0 < s[0] < self.capacity and 0 < s[1] < self.capacity))

    def score(self, s):
        return float(self.event(s) or 1 - max(abs(s[0] - 1.3), abs(s[1] - 1.3)) / 1.3)

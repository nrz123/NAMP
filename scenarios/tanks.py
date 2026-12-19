"""储罐任务。相位、泵约束、终止事件和评分均由场景定义。"""

from math import pi, sin

import numpy as np

from namp import Environment


class Pump(Environment):
    # 每一行是一个代表动作。[:, None] 把长度 5 的数组变成 5 行 1 列。
    # 两个候选 Q 相等时，argmax 先取下标较小的那个。
    actions = np.array([0.0, -1.0, 1.0, -0.5, 0.5])[:, None]

    def training_identity(self):
        """沿用 R131 储罐存档的字段，保持现有 C 与 PUCT 可直接接续。"""
        return dict(
            env=type(self).__name__, goal=self.goal, nuisance=None, geometry=None, exit_horizon=0
        )

    def transition(self, state, action):
        return self.next_state(*state, min(1.0, max(-1.0, float(action[0]))))


# 单罐状态为 (液位, 相位)。需求随相位周期变化，泵的最大供给量为 1.2。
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
    # 双罐状态为 (x, y, t)。t 是离散相位，格内采样只扰动两个液位。
    fixed_axes = (2,)
    fractional_queries = 0
    limit = 12
    goal = (1.3, 1.3)
    capacity = 2.6

    def initial(self, rng):
        # 案例号同时决定初态范围。演示案例 435100 从低液位开始。
        if self.seed >= 324000:
            return (*rng.uniform(0.45, 0.65, size=2), float(rng.choice([2, 5])))
        return (*rng.uniform(0.5, 2.1, size=2), float(rng.integers(6)))

    @staticmethod
    def demand(t):
        # 每 6 步一个周期。相位 0 是 A 罐用水高峰，相位 3 是 B 罐用水高峰。
        i = int(t % 6)
        return (2.1 if i == 0 else 0.3, 2.1 if i == 3 else 0.3)

    def next_state(self, x, y, t, u):
        self.fractional_queries += int(t != round(t))
        # 两罐每步共分 1.2 单位水。u 越大，A 分得越多，B 分得越少。
        # 演示第一步 t=5、u=0.5，A 净增 0.9−0.3=0.6，B 净增 0.3−0.3=0。
        a, b = self.demand(t)
        return x + 0.6 * (1 + u) - a, y + 0.6 * (1 - u) - b, (t + 1) % 6

    def event(self, s):
        # 任一罐见底或达到容量上限就返回 −1，形成失败锚点。
        # 安全时返回 0。坚持到期限算成功由 run_case 在任务结束时判定。
        return -int(not (0 < s[0] < self.capacity and 0 < s[1] < self.capacity))

    def score(self, s):
        # 用偏离目标液位 1.3 更远的那个罐评分。该分数用于真实轨迹反馈。
        return float(self.event(s) or 1 - max(abs(s[0] - 1.3), abs(s[1] - 1.3)) / 1.3)

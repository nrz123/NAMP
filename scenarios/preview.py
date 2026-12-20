"""R150 场景适配。保留真实转移，用周期负荷和两个极端控制估计安全余量。"""

from math import tanh

import numpy as np

from scenarios.horizons import Following, Heat, Production, Reserve


class Preview:
    """适用于这里的单输入、仿射、已知周期外源系统。无可行性求解器。"""

    look = 12

    def initial(self, rng):
        state = super().initial(rng)
        # 只在建立环境时识别相位对应的仿射系数，记录 4 × 16 次方程调用。
        self.equations = []
        for t in range(self.period):
            b = np.array(self.advance(0, 0, t, 0))
            A = np.array([self.advance(1, 0, t, 0), self.advance(0, 1, t, 0)]).T - b[:, None]
            B = np.array(self.advance(0, 0, t, 1)) - b
            self.equations.append((A, B, b))
        self.profiles = [self.profile(t) for t in range(self.period)]
        return state

    def profile(self, phase):
        # 每行给出未来第 h 步第一物理量的仿射表达式。两条曲线分别固定 u=±1。
        A = np.eye(2)
        b = np.zeros(2)
        u = np.zeros(2)
        lines = []
        for i in range(self.look + 1):
            lines.append((*A[0], b[0], abs(u[0])))
            M, v, c = self.equations[(phase + i) % self.period]
            A, b, u = M @ A, M @ b + c, M @ u + v
        return np.array(lines).T.copy()

    def feat(self, state):
        # 以零输入下三步后的第一物理量替代当前第一维，保留第二维和离散相位。
        x, y, t = state
        a, b, c, _ = self.profiles[int(t)][:, 3]
        return np.array([a * x + b * y + c, y, t])

    def feature_to_state(self, feature):
        z, y, t = feature
        a, b, c, _ = self.profiles[int(t)][:, 3]
        return np.array([(z - b * y - c) / a, y, t])

    def envelope(self, state):
        x, y, t = state
        a, b, c, r = self.profiles[int(t)]
        center = a * x + b * y + c
        return center - r, center + r

    def margin(self, state):
        # 低侧用能达到的高轨迹衡量，高侧同理。不同时间的乐观余量不保证能同时实现。
        low, high = self.bounds[0]
        down, up = self.envelope(state)
        return min(up.min() - low, high - down.max()) / (high - low)

    def score(self, state):
        if self.event(state):
            return -1.0
        return tanh(8 * self.margin(state))

    def waypoint_reward(self, state):
        # 安全区中心最多仍为 0.15，余量接近零时提前扣分。奖励不改变物理终止边界。
        return 0.0 if self.event(state) else 0.15 - 0.55 * (1 - self.score(state))

    def training_identity(self):
        return dict(task=type(self).__name__, preview=self.look, version=1)


class StockPreview(Preview, Production):
    pass


class EnergyPreview(Preview, Reserve):
    def envelope(self, state):
        # 电网功率有硬界，连续加减功率时，达到边界后只能保持。扣除超出部分的累计量。
        down, up = super().envelope(state)
        low, high = self.bounds[1]
        ramp = self.equations[0][1][1] * np.arange(self.look + 1)
        down += np.maximum(0, low - state[1] + ramp).cumsum()
        up -= np.maximum(0, state[1] + ramp - high).cumsum()
        return down, up


class ThermalPreview(Preview, Heat):
    pass


class GapPreview(Preview, Following):
    pass

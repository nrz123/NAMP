"""只提供一步名义模型。扰动序列按回合固定，只有实际执行和对应轨迹副本读取。"""

from math import sin, sqrt, tanh

import numpy as np

from namp import Environment


class Disturbed(Environment):
    actions = [[0.0], [-1.0], [1.0], [-0.5], [0.5]]
    fixed_axes = (2,)
    limit = 24
    shocks = (-1, 0, 1)
    probabilities = (0.2, 0.6, 0.2)

    def initial(self, rng):
        initial = self.start(rng)
        self.noise = rng.choice(self.shocks, self.limit, p=self.probabilities)
        return (*initial, 0)

    def resample_future(self, seed):
        self.noise[self.steps :] = np.random.default_rng(seed).choice(
            self.shocks, self.limit - self.steps, p=self.probabilities
        )

    def transition(self, state, action):
        if state[2] >= self.limit:
            return state
        return (*self.advance(*state, action[0], 0), state[2] + 1)

    def step(self, action):
        # 配对分支 deepcopy 后在同一时刻受到相同冲击。预测次数不影响噪声。
        self.calls += 1
        self.s = np.array(
            (*self.advance(*self.s, action[0], int(self.noise[self.steps])), self.steps + 1),
            float,
        )
        self.steps += 1
        return self.s.copy()

    def event(self, s):
        return -int(abs(s[0]) > self.bounds[0] or abs(s[1]) > self.bounds[1])

    def score(self, s):
        if self.event(s):
            return -1.0
        x, y = s[0] / self.bounds[0], s[1] / self.bounds[1]
        return 1 - 1.6 * x * x - 0.4 * y * y

    def waypoint_reward(self, s):
        return 0.0 if self.event(s) else 0.016 + 0.008 * self.score(s)

    def training_identity(self):
        return dict(task=type(self).__name__, limit=self.limit, version=155)


class Buffer(Disturbed):
    """库存偏差和产能档位。调档延迟一步，高峰消耗超过最大产能。"""

    bounds = (12, 4)

    def start(self, rng):
        return int(rng.integers(-7, 8)), int(rng.integers(-2, 3))

    def advance(self, x, y, t, u, noise):
        demand = 6 if 10 <= t < 16 else (1 if t % 2 else 0)
        return round(x) + round(y) - demand + noise, max(-4, min(4, round(y) + round(2 * u)))


class Cascade(Disturbed):
    """两级串联水槽。上游流量与液位平方根成正比，下游出现高峰用水。"""

    bounds = (3.0, 3.0)

    def start(self, rng):
        return rng.uniform(-1.5, 1.5), rng.uniform(-1.4, 1.4)

    def advance(self, x, y, t, u, noise):
        flow = 1.35 * sqrt(max(0, 1 + y / 3.3))
        demand = (1.87 if 11 <= t < 17 else 1.17) + 0.13 * sin(1.7 * t)
        return x + flow - demand + 0.12 * noise, y + 1.35 + 0.76 * u - flow


class Servo(Disturbed):
    """非线性弹性伺服，位移与速度受周期外力、摩擦与短时冲击影响。"""

    bounds = (2.2, 1.25)

    def start(self, rng):
        return rng.uniform(-1.35, 1.35), rng.uniform(-0.45, 0.45)

    def advance(self, x, y, t, u, noise):
        v = (
            0.87 * y
            - 0.065 * x**3
            - 0.045 * tanh(4 * y)
            + 0.35 * u
            + 0.24 * sin(0.48 * t)
            + 0.095 * noise
        )
        return x + v, v


class Pendulum(Disturbed):
    """简化倒立摆。重力与角度正弦相关，中段执行器暂时降额。"""

    bounds = (0.85, 0.65)

    def start(self, rng):
        return rng.uniform(-0.38, 0.38), rng.uniform(-0.14, 0.14)

    def advance(self, x, y, t, u, noise):
        v = 0.9 * y + 0.18 * sin(x) + (0.095 if 9 <= t < 15 else 0.22) * u + 0.037 * noise
        return x + v, v


class Thermal(Disturbed):
    """热储能。加热功率的响应缓慢，负荷高峰连续八步，热损失随温差增大。"""

    bounds = (3.4, 1.6)
    limit = 32

    def start(self, rng):
        return rng.uniform(-1.6, 1.6), rng.uniform(-0.45, 0.45)

    def advance(self, x, y, t, u, noise):
        load = 0.98 if 14 <= t < 22 else 0.04
        return 0.96 * x - 0.004 * x**3 + 0.57 * y - load + 0.12 * noise, 0.81 * y + 0.29 * u


class Drift(Disturbed):
    """侧向漂移与横向速度。中段横流持续，控制能力同时减弱，阻力与速度平方相关。"""

    bounds = (3.0, 1.15)
    limit = 32

    def start(self, rng):
        return rng.uniform(-1.6, 1.6), rng.uniform(-0.36, 0.36)

    def advance(self, x, y, t, u, noise):
        gust = 12 <= t < 21
        a = 0.16 * u + 0.235 if gust else 0.26 * u + 0.04 * sin(0.4 * t)
        v = 0.91 * y - 0.08 * y * abs(y) + a + 0.055 * noise
        return x + v, v

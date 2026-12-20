"""长时域合成任务。一步控制改变快变量，库存、温度和车距等量逐步积累。"""

from math import cos, pi

from scenarios.diverse import Cycle


class Horizon(Cycle):
    """16 步周期，连续运行 24 步。相位是状态的一部分，试算不访问真实步数。"""

    limit = 24
    period = 16

    def initial(self, rng):
        # 每条轨迹的外源幅度已知，模型预测、实际执行和所有对照共用同一条曲线。
        self.amplitude = rng.uniform(0.90, 1.10)
        return (*self.start(rng), float(rng.integers(4)))

    def transition(self, state, action):
        x, y, t = state
        a, b = self.advance(x, y, int(t), action[0])
        return a, b, (t + 1) % self.period

    def outcome(self, state):
        for value, (low, high), labels in zip(state[:2], self.bounds, self.causes):
            if value < low:
                return labels[0]
            if value > high:
                return labels[1]
        return "safe"

    def event(self, state):
        return -int(self.outcome(state) != "safe")


class Production(Horizon):
    """在制产线有惯性，今天的指令改变下一步产出。高峰需求可超过满产能力。"""

    bounds = ((0, 7.5), (0, 2.8))
    causes = (("shortage", "overflow"), ("rate_low", "rate_high"))

    def start(self, rng):
        return rng.uniform(2.7, 5.2), rng.uniform(0.8, 1.8)

    def advance(self, stock, rate, t, u):
        load = 1.36 + self.amplitude * (1.82 if 6 <= t < 11 else -0.70)
        return stock + rate - load, 0.72 * rate + 0.28 * 1.4 * (1 + u)

    def error2(self, s):
        return ((s[0] - 3.75) / 2.8) ** 2 + ((s[1] - 1.4) / 1.2) ** 2


class Reserve(Horizon):
    """有限储能和慢速供电。控制电网功率的增量，电池即时平衡净负荷。"""

    bounds = ((0, 6.4), (0, 2.0))
    causes = (("depleted", "overcharge"), ("grid_low", "grid_high"))

    def start(self, rng):
        return rng.uniform(2.8, 4.9), rng.uniform(0.7, 1.4)

    def advance(self, energy, grid, t, u):
        load = 1.25 + self.amplitude * (1.5 if 7 <= t < 12 else -0.65)
        grid = grid + 0.22 * u
        return energy + grid - load, grid

    def error2(self, s):
        return ((s[0] - 3.2) / 2.4) ** 2 + ((s[1] - 1.25) / 0.85) ** 2


class Heat(Horizon):
    """空气和围护结构双热容。高温期间限制制冷功率，墙体响应慢。"""

    bounds = ((20, 25), (12, 38))
    causes = (("cold", "hot"), ("wall_low", "wall_high"))

    def start(self, rng):
        return rng.uniform(21.3, 23.5), rng.uniform(21, 25)

    def advance(self, air, wall, t, u):
        outdoor = 25 - self.amplitude * 10 * cos(2 * pi * t / self.period)
        power = 0.68 if 7 <= t < 11 else 1.8
        return (
            air + 0.18 * (wall - air) + 0.108 * (outdoor - air) + power * u,
            wall + 0.05 * (air - wall) + 0.09 * (outdoor - wall),
        )

    def error2(self, s):
        return ((s[0] - 22.5) / 1.8) ** 2 + ((s[1] - 22.5) / 5.5) ** 2


class Following(Horizon):
    """相对名义车速的偏差经一阶惯性变化，车距积分累积两车的速度差。"""

    bounds = ((-4.5, 4.5), (-3, 3))
    causes = (("too_close", "too_far"), ("slow", "fast"))

    def start(self, rng):
        return rng.uniform(-1.6, 1.6), rng.uniform(-0.6, 0.6)

    def advance(self, gap, speed, t, u):
        lead = self.amplitude * (1.68 if t < 6 or t >= 14 else -1.68)
        speed = 0.86 * speed + 0.14 * 2.8 * u
        return gap + lead - speed, speed

    def error2(self, s):
        return (s[0] / 3.0) ** 2 + (s[1] / 2.3) ** 2

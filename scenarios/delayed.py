"""两个 26 步确定性仿真。快变量受短周期激励，慢变量累积；统一沿用六步锚点。"""

from scenarios.bounded import BoundedReward
from scenarios.horizons import Horizon
from scenarios.preview import Preview


class Delayed(BoundedReward, Preview, Horizon):
    limit = 26
    period = 26

    def training_identity(self):
        return dict(super().training_identity(), period=self.period, limit=self.limit)


class Flood(Delayed):
    """调洪库。库容积分入流和泄流之差，闸门有惯性，洪峰前须留出库容。"""

    bounds = ((0, 11), (0, 2.7))
    causes = (("dry", "spill"), ("gate_low", "gate_high"))

    def start(self, rng):
        return rng.uniform(4.0, 7.0), rng.uniform(0.7, 1.4)

    def advance(self, volume, gate, t, u):
        inflow = self.amplitude * (3.73 if 14 <= t < 20 else 1.05) + (0.12 if t % 2 else -0.12)
        gate = 0.84 * gate + 0.16 * 1.35 * (1 + u)
        return volume + inflow - gate, gate


class Wheel(Delayed):
    """简化卫星动量卸载。外力矩有长期偏置和短周期波动，观测窗口内卸载能力下降。"""

    bounds = ((-5.0, 5.0), (-1.0, 1.0))
    causes = (("negative_limit", "saturated"), ("torque_low", "torque_high"))

    def start(self, rng):
        return rng.uniform(-1.3, 1.3), rng.uniform(-0.25, 0.25)

    def advance(self, momentum, torque, t, u):
        observing = 13 <= t < 21
        load = self.amplitude * (1.09 if observing else 0.13) + (0.10 if t % 4 < 2 else -0.10)
        torque = 0.78 * torque + 0.22 * u
        return 0.995 * momentum + load - (0.18 if observing else 1.0) * torque, torque

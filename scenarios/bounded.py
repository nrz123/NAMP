"""R151 安全轨迹的阶段奖励统一有界。三个格点特征和仿真动力学沿用 R150。"""

from scenarios.preview import EnergyPreview, GapPreview, StockPreview, ThermalPreview

LOW, HIGH = 0.008, 0.024
SIGNED_LOW, SIGNED_HIGH = -0.015, 0.008


class BoundedReward:
    def __init__(self, seed, *, look=6, verify_immediate=True, signed=False, calibrate=False):
        if look < 3:
            raise ValueError("the state chart needs a three-step zero-input projection")
        self.signed = signed
        if calibrate:
            if signed:
                raise ValueError("use the bounded positive reward for calibration")
            self.root_reward_width = HIGH - LOW
        self.look = look
        self.verify_immediate = verify_immediate
        super().__init__(seed)

    def waypoint_reward(self, state):
        # 只有安全步得到奖励。失败单独作为负锚点进入转移图，避免重复扣分。
        if self.event(state):
            return 0.0
        if self.signed:
            # 探索组把分辨率集中在仍有正余量的区域，非正余量扣分封底。
            return SIGNED_LOW + (SIGNED_HIGH - SIGNED_LOW) * max(0, self.score(state))
        return LOW + (HIGH - LOW) * (1 + self.score(state)) / 2

    def training_identity(self):
        identity = dict(
            task=type(self).__name__,
            preview=self.look,
            verify_immediate=self.verify_immediate,
            reward=[SIGNED_LOW, SIGNED_HIGH] if self.signed else [LOW, HIGH],
            version=1,
        )
        if hasattr(self, "root_reward_width"):
            identity["calibration"] = "two-step-residual-v1"
        return identity


class Stock(BoundedReward, StockPreview):
    pass


class Energy(BoundedReward, EnergyPreview):
    pass


class Thermal(BoundedReward, ThermalPreview):
    pass


class Gap(BoundedReward, GapPreview):
    pass

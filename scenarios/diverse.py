"""R148 五个独立的仿真任务。状态、转移、约束和目标均在场景层定义。"""

from math import cos, exp, hypot, pi, sin

from namp import Environment
from scenarios.navigation import Navigation

ONE = [[0.0], [-1.0], [1.0], [-0.5], [0.5]]


class Tracking:
    """非终止步使用同一归一化误差函数。终止事件始终优先。"""

    def score(self, state):
        return float(self.event(state) or exp(-0.5 * self.error2(state)))

    def waypoint_reward(self, state):
        return 0.0 if self.event(state) else 0.15 * self.score(state)


class Balance(Tracking, Navigation):
    """单铰链倒立摆。0 为竖直向上，每个控制步积分 0.1 秒。"""

    actions = ONE
    limit = 16
    substeps = 5
    xml = """
    <mujoco>
      <option timestep="0.02" gravity="0 0 -9.81"/>
      <worldbody><body>
        <joint name="pivot" type="hinge" axis="0 1 0" damping="0.07"/>
        <geom type="capsule" fromto="0 0 0 0 0 1" size=".025" mass="1"/>
      </body></worldbody>
      <actuator><motor joint="pivot" gear="3"/></actuator>
    </mujoco>"""

    def initial(self, rng):
        return rng.uniform(-0.32, 0.32), rng.uniform(-0.8, 0.8)

    def transition(self, state, action):
        q, v = self.integrate(state[:1], state[1:], action)
        return q[0], v[0]

    def event(self, s):
        return -int(abs(s[0]) >= 0.50)

    def error2(self, s):
        return (s[0] / 0.20) ** 2 + (s[1] / 1.0) ** 2


class Arm(Tracking, Navigation):
    """水平面两连杆，扭矩控制。到达指定关节姿态并减速。"""

    limit = 12
    substeps = 5
    xml = """
    <mujoco>
      <option timestep=".03" gravity="0 0 0"/>
      <worldbody><body>
        <joint name="shoulder" type="hinge" axis="0 0 1" damping=".38"/>
        <geom type="capsule" fromto="0 0 0 .50 0 0" size=".025" mass="1"/>
        <body pos=".50 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1" damping=".17"/>
          <geom type="capsule" fromto="0 0 0 .4 0 0" size=".025" mass=".65"/>
        </body>
      </body></worldbody>
      <actuator><motor joint="shoulder" gear="2"/><motor joint="elbow" gear=".55"/></actuator>
    </mujoco>"""

    def initial(self, rng):
        return rng.uniform(-0.7, 0.05), rng.uniform(0.1, 1.4), *rng.uniform(-0.45, 0.45, 2)

    def transition(self, state, action):
        q, v = self.integrate(state[:2], state[2:], action)
        return *q, *v

    def event(self, s):
        a, b, u, v = s
        if abs(a) >= 1.8 or abs(b) >= 2.4:
            return -1
        return int(hypot(a - 0.45, b - 0.65) <= 0.18 and hypot(u, v) <= 0.55)

    def error2(self, s):
        a, b, u, v = s
        return ((a - 0.45) ** 2 + (b - 0.65) ** 2) / 0.55**2 + (u * u + v * v) / 2.0**2


class Cycle(Tracking, Environment):
    """周期性外部输入由相位唯一确定。格内采样保留离散相位。"""

    limit = 12
    actions = ONE
    fixed_axes = (2,)


class Climate(Cycle):
    """室温、墙温、日内相位。墙体蓄热导致外界变化滞后传至室内。"""

    def initial(self, rng):
        return rng.uniform(20.3, 23.7), rng.uniform(17, 27), float(rng.integers(12))

    def transition(self, state, action):
        air, wall, t = state
        outside = 22 + 12 * sin(pi * t / 6)
        return (
            air + 0.20 * (wall - air) + 0.085 * (outside - air) + 1.55 * action[0],
            wall + 0.10 * (air - wall) + 0.15 * (outside - wall),
            (t + 1) % 12,
        )

    def event(self, s):
        return -int(not 20 <= s[0] <= 24)

    def error2(self, s):
        return ((s[0] - 22) / 1.4) ** 2 + ((s[1] - 22) / 6) ** 2


class Battery(Cycle):
    """荷电比例、上步电网功率、相位。正控制表示放电，充放电均有损耗。"""

    @staticmethod
    def load(t):
        return 1.1 + 0.86 * sin(pi * t / 6) + 0.28 * cos(pi * t / 3)

    def initial(self, rng):
        t = float(rng.integers(12))
        return rng.uniform(0.36, 0.78), min(1.50, max(0.1, self.load(t - 1))), t

    def transition(self, state, action):
        soc, _, t = state
        power = 0.8 * action[0]
        net = power / 0.93 if power > 0 else 0.93 * power
        return soc - 0.18 * net, self.load(t) - power, (t + 1) % 12

    def event(self, s):
        return -int(not (0.10 <= s[0] <= 0.95 and 0 <= s[1] <= 1.50))

    def error2(self, s):
        return ((s[0] - 0.55) / 0.30) ** 2 + ((s[1] - 1.1) / 0.4) ** 2


class Inventory(Cycle):
    """现货、在途订单、相位。当前订单从下一步开始可用于满足需求。"""

    demand = (1.0, 1.3, 2.4, 1.8, 0.6, 0.5, 0.6, 1.2, 2.3, 1.7, 0.7, 0.5)

    def initial(self, rng):
        return rng.uniform(1.7, 3.8), rng.uniform(0.9, 1.7), float(rng.integers(12))

    def transition(self, state, action):
        stock, pending, t = state
        return stock + pending - self.demand[int(t) % 12], 1.2 * (1 + action[0]), (t + 1) % 12

    def event(self, s):
        return -int(not 0 <= s[0] <= 5.0)

    def error2(self, s):
        return ((s[0] - 2.5) / 1.35) ** 2 + ((s[1] - 1.2) / 1.0) ** 2

"""MuJoCo 导航仿真。规划查询和实际执行使用同一套动力学，试算不会推进真实状态。"""

from functools import cache
from itertools import product
from math import cos, hypot

import mujoco as mj

from namp import Environment


@cache
def _model(xml):
    return mj.MjModel.from_xml_string(xml)


class Navigation(Environment):
    # 两维连续控制用九个代表动作拟合二次曲面。零动作在并列时排在首位。
    actions = list(product((0, -1, 1), repeat=2))
    substeps = 1

    def __init__(self, seed):
        self.model = _model(self.xml)
        self.data = mj.MjData(self.model)
        super().__init__(seed)

    def integrate(self, q, v, control):
        # 每次从传入的状态开始。模型无接触求解、隐含执行器状态或随时间变化的外力。
        data = self.data
        mj.mj_resetData(self.model, data)
        data.qpos[:] = q
        data.qvel[:] = v
        data.ctrl[:] = control
        mj.mj_step(self.model, data, nstep=self.substeps)
        return data.qpos, data.qvel

    def training_identity(self):
        return dict(task=type(self).__name__, version=1, engine=mj.__version__)


class Inertia2D(Navigation):
    """平面质点，状态 (x,y,vx,vy)。圆障碍半径已经计入运动体半径。"""

    limit = 24
    obstacles = ((2.45, -0.32, 0.8), (5.3, 0.42, 0.8))
    goal = (7.8, 0.0)
    radius = 0.6
    stop_speed = 0.85
    xml = """
    <mujoco>
      <option timestep="0.35" gravity="0 0 0"/>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0" damping="0.17"/>
        <joint name="y" type="slide" axis="0 1 0" damping="0.17"/>
        <geom type="sphere" size="0.12" mass="1"/>
      </body></worldbody>
      <actuator>
        <motor joint="x" gear="2"/>
        <motor joint="y" gear="2"/>
      </actuator>
    </mujoco>"""

    def initial(self, rng):
        return 0, rng.uniform(-0.45, 0.45), rng.uniform(1.4, 1.9), rng.uniform(-0.2, 0.2)

    def transition(self, state, action):
        q, v = self.integrate(state[:2], state[2:], action)
        # 单步欧拉积分对应一段直线。检查整条线段，避免高速一步跨过圆障碍。
        x, y = state[:2]
        dx, dy = q[0] - x, q[1] - y
        length2 = dx * dx + dy * dy
        if length2:
            for cx, cy, r in self.obstacles:
                t = min(1, max(0, ((cx - x) * dx + (cy - y) * dy) / length2))
                px, py = x + t * dx, y + t * dy
                if hypot(px - cx, py - cy) <= r:
                    return px, py, *v
        return *q, *v

    def outcome(self, state):
        x, y, vx, vy = state
        if any(hypot(x - cx, y - cy) <= r for cx, cy, r in self.obstacles):
            return "obstacle"
        if not -1 < x < 9 or abs(y) >= 2.2:
            return "boundary"
        if hypot(x - self.goal[0], y) <= self.radius and hypot(vx, vy) <= self.stop_speed:
            return "goal"
        return "running"

    def event(self, state):
        result = self.outcome(state)
        return int(result == "goal") - int(result in ("obstacle", "boundary"))

    def search_context(self, state):
        x, y, vx, vy = state
        return (self.goal[0] - x) / 8, self.goal[1] - y, vx / 2, vy / 2

    def score(self, state):
        x, y, vx, vy = state
        distance = hypot(x - self.goal[0], y)
        return self.event(state) or max(-1, 1 - distance / 8 - 0.04 * hypot(vx, vy))


class DroneGates(Navigation):
    """定速飞行的滚转与升力模型。状态 (x,y,z,滚转角,横向速度,竖直速度,滚转角速度)。"""

    limit = 20
    # x 每个控制步前进 0.5 m，门框在完整控制步上判定。格内采样保持该进度不变。
    fixed_axes = (0,)
    DEFAULT_GATE_PEAK = 0.30
    gates = ((2.5, 0.65, 2.45), (5.5, -0.65, 1.55), (8.5, 0.65, 2.45))
    half_width = 0.55
    half_height = 0.55
    substeps = 5
    xml = """
    <mujoco>
      <option timestep="0.05" gravity="0 0 -9.81"/>
      <worldbody><body>
        <joint name="x" type="slide" axis="1 0 0"/>
        <joint name="y" type="slide" axis="0 1 0" damping="0.4"/>
        <joint name="z" type="slide" axis="0 0 1" damping="0.4"/>
        <joint name="roll" type="hinge" axis="1 0 0" damping="0.12"/>
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.018"/>
        <site name="center" pos="0 0 0"/>
      </body></worldbody>
      <actuator>
        <motor site="center" gear="0 0 1 0 0 0" ctrlrange="0 16"/>
        <motor joint="roll" ctrlrange="-0.7 0.7"/>
      </actuator>
    </mujoco>"""

    def __init__(self, seed, *, gate_anchor_peak=DEFAULT_GATE_PEAK):
        # 三道门的峰值之和默认小于一次终点奖励。置零可重放旧版评分。
        if not 0 <= gate_anchor_peak <= 1:
            raise ValueError("gate_anchor_peak must lie in [0, 1]")
        self.gate_anchor_peak = gate_anchor_peak
        super().__init__(seed)

    def initial(self, rng):
        return 0, rng.uniform(-0.2, 0.2), rng.uniform(1.8, 2.2), 0, 0, 0, 0

    def transition(self, state, action):
        # 动作 0 控制目标侧倾角，动作 1 控制额外升力。由机体系推力自然产生侧向运动。
        _, _, _, angle, vy, vz, rate = state
        thrust = (9.81 + 3.5 * action[1]) / max(0.7, cos(angle))
        torque = 0.6 * (-0.45 * action[0] - angle)
        q, v = self.integrate(state[:4], (2, vy, vz, rate), (thrust, torque))
        return round(q[0], 9), *q[1:], *v[1:]

    def outcome(self, state):
        x, y, z, angle = state[:4]
        if abs(y) >= 2 or not 0.25 < z < 3.75 or abs(angle) >= 1.1:
            return "boundary"
        for gx, gy, gz in self.gates:
            # 直接比较门框坐标，避免 3.0 - 2.45 的舍入误差把接触上沿判成通过。
            if x == gx and not (
                gy - self.half_width < y < gy + self.half_width
                and gz - self.half_height < z < gz + self.half_height
            ):
                return "gate"
        return "goal" if x >= 10 else "running"

    def event(self, state):
        result = self.outcome(state)
        return int(result == "goal") - int(result in ("gate", "boundary"))

    def waypoint_reward(self, state):
        # x 严格递增，每道门只在穿过门平面的这一步计分。门内仍可继续飞行。
        x, y, z = state[:3]
        for gx, gy, gz in self.gates:
            if x == gx and not self.event(state):
                dy = (y - gy) / self.half_width
                dz = (z - gz) / self.half_height
                return self.gate_anchor_peak * (1 - dy**2) * (1 - dz**2)
        return 0.0

    def search_context(self, state):
        x, y, z, angle, vy, vz, rate = state
        gx, gy, gz = next((g for g in self.gates if g[0] > x), (10, 0, 2))
        return (gx - x) / 3, gy - y, gz - z, angle, vy, vz, rate

    def feedback_extension(self, steps):
        # 门在第 5、11、17 步。窗口恰好在门前结束时，检查下一步能否通过。
        return int(any(self.s[0] + 0.5 * (steps + 1) == g[0] for g in self.gates))

    def score(self, state):
        x, y, z = state[:3]
        if event := self.event(state):
            return event
        # 反馈窗口恰好在门上结束时评价当前门。保留到终点的分数空间，避免超过 1。
        if reward := self.waypoint_reward(state):
            return x / 10 + (1 - x / 10) * reward
        _, ty, tz = next((g for g in self.gates if g[0] > x), (10, 0, 2))
        return max(-1, x / 10 - 0.2 * hypot(y - ty, z - tz))

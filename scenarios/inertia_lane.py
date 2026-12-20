"""六步局部停靠的场景奖励。仅使用当前观测、地图几何和实际剩余时间。"""

from math import exp, hypot, sqrt


class LaneAnchor:
    def __init__(self, env):
        self.env = env
        # 按起始时的横向漂移选择绕行侧。整段保持方向，避免在障碍前来回切换。
        x, y, vx, vy = env.s
        cx, cy, r = env.obstacles[-1]
        lead = max(0.0, min(0.55, (cx - x) / max(0.5, vx)))
        side = 1 if y + lead * vy >= cy else -1
        self.lane = cy + side * (r + 0.23)

    def center(self, x):
        # 横坐标越过障碍中心后平滑回到终点轴线。
        start = self.env.obstacles[-1][0]
        u = min(1.0, max(0.0, (x - start) / 2.30))
        return self.lane * (1 - u * u * (3 - 2 * u))

    def __call__(self, state):
        env = self.env
        x, y, vx, vy = state
        cx, cy, r = env.obstacles[-1]
        # 在本次真实决策内固定巡航需求。推演节点不读取未来动作、精确价值或剩余路径。
        remaining = max(1, env.limit - env.steps)
        pace = (env.goal[0] - 0.3 - env.s[0]) / (0.35 * remaining)
        cruise = min(2.85, max(2.15, pace + 0.75))
        d = env.goal[0] - 0.12 - x
        desired = (
            min(cruise, sqrt(4.4 * max(0.0, d) + 0.04) + 0.25) if d > 0 else max(-1.0, 1.5 * d)
        )
        # 位置和短时漂移共同描述横向偏差，兼顾绕障与过障后的回正。
        lateral = (y - self.center(x)) / 0.65
        drift = (y + 0.50 * vy - self.center(x + 0.50 * max(0.0, vx))) / 0.42
        speed = (vx - desired) / 0.76
        # 当前惯性方向线段的最近点离障碍过近时，降低非终止奖励。
        tau = min(
            0.45, max(0.0, ((cx - x) * vx + (cy - y) * vy) / max(1e-8, vx * vx + vy * vy))
        )
        gap = hypot(cx - x - tau * vx, cy - y - tau * vy) - r
        risk = max(0.0, 0.07 - gap) / 0.17
        return 0.30 * exp(
            -0.5 * (lateral * lateral + drift * drift + speed * speed + risk * risk)
        )

"""确定性向量环境。规划调用 transition，只有 step 改变真实状态。"""

from abc import ABC, abstractmethod

import numpy as np


class Environment(ABC):
    actions: np.ndarray  # 代表动作矩阵，每个分量均在 [-1, 1]
    limit: int
    gamma = 0.97
    fixed_axes: tuple[int, ...] = ()  # 格内重采样时保留原始值的维度
    # Raw physical state axes on which translating a start translates every
    # successor by exactly the same amount for fixed control and other state.
    # Event, reward and value functions do not need to share this symmetry.
    translation_axes: tuple[int, ...] = ()
    state_domain = None  # Optional StateDomain in the coordinates returned by feat().

    def __init__(self, seed: int):
        self.seed = seed
        self.calls = self.steps = self.resets = 0
        self.actions = np.asarray(self.actions, float)
        if (
            self.actions.ndim != 2
            or not self.actions.size
            or not np.all(abs(self.actions) <= 1)
        ):
            raise ValueError("actions must be a nonempty matrix in [-1, 1]")
        if self.limit < 1 or not 0 < self.gamma < 1:
            raise ValueError("expected limit >= 1 and gamma in (0, 1)")
        self.reset(seed)

    @abstractmethod
    def initial(self, rng):
        """返回初始状态向量。"""

    @abstractmethod
    def transition(self, state, action):
        """给定状态和动作，返回新状态，不改变输入或当前环境。"""

    @abstractmethod
    def event(self, state) -> int:
        """返回 -1（失败）、0（继续）或 1（成功）。"""

    @abstractmethod
    def score(self, state) -> float:
        """返回 [-1, 1] 内的任务得分。"""

    def waypoint_reward(self, state) -> float:
        """到达非终止里程碑时的一次性奖励。场景负责保证不会因停留而重复触发。"""
        return 0.0

    def search_context(self, state):
        """场景可提供与格点维数相同的任务特征，如相对目标和速度。"""
        return None

    def resample_future(self, seed: int):
        """供 ReliableConfig 的仿真副本调用。只改尚未执行的随机扰动。"""
        raise NotImplementedError("provide future noise sampling for paired retesting")

    def feedback_extension(self, steps):
        """离下一阶段事件很近时，可在两个仿真副本上多比较一步。"""
        return 0

    def training_identity(self):
        """任务提供存档标识。若目标或动力学可变，子类须把关键参数加入标识。"""
        return {"task": type(self).__name__}

    # 默认直接按状态切格。若另选特征空间，需同时提供从特征还原状态的方法。
    def feat(self, state):
        return state

    def feature_to_state(self, feature):
        return feature

    def reset(self, seed):
        self.resets += 1
        self.steps = 0
        # s 只保存环境当前所在的状态。规划时可以从其他假设状态试算后继。
        self.s = np.asarray(self.initial(np.random.default_rng(seed)), float)
        return self.s.copy()

    def predict(self, state, action):
        # predict 用来试算，不写回 s。真实执行也会经过这里，因此 calls 包含真实步。
        self.calls += 1
        return np.asarray(self.transition(state, action), float)

    def predict_translations(self, states, actions, axes):
        """Return physical outcomes and ordered additive steps on declared axes.

        The default is a single displacement. Integrators with multiple additions
        can report the actual steps to preserve their original rounding order.
        """
        if len(actions) > 1 and callable(getattr(self, "predict_many", None)):
            out = self.predict_many(states, actions)
        else:
            out = np.array([self.predict(x, a) for x, a in zip(states, actions, strict=True)])
        return out, (out[:, axes] - states[:, axes])[None, :, :]

    def step(self, action):
        # 只有 step 把预测结果写回环境。调试时不要在监视表达式里反复调用 step。
        self.s = self.predict(self.s, action)
        self.steps += 1
        return self.s.copy()

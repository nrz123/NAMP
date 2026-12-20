"""正式规划参数。单次真实动作的迭代数与轨迹窗口的长度独立。"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class FixedConfig:
    """R152 及更早的固定尺度配置，兼容已存档的参数结构。"""

    dynamic_scales = False

    # 精度及局部采样
    seed: int = 73  # 规划采样和网络初始化的随机种子，场景初态可用独立的种子
    warmup: int = 40  # 估计初始格长所用的转移数，启用 B 时也用于拟合动力学
    samples: int = 4  # 每个格点动作在估计组和验证组各自的初始样本数
    sample_cap: int = 8  # 每组扩容后的样本数上限
    gaussian_sigma: float | None = None  # 默认整格均匀采样。仅复现历史高斯实验时传入标准差
    use_b: bool = False  # True 使用预热数据拟合 B，False 用环境的精确转移试算
    fit: bool = True  # 从代表动作的 Q 拟合二次曲面，尝试增加一个连续动作
    evidence_min: int = 4  # 历史高斯模式下校正偏移所需的真实出发次数
    offset_rate: float = 0.2  # 历史高斯模式下的偏移更新比例，0 关闭校正

    # 按需建链及粗层外推
    budget: int = 14  # 细图初始格点预算，预留一部分给粗层提出的补点请求
    budget_cap: int = 18  # 扩容后的格点预算上限
    omitted_limit: float = 0.2  # 预算外仍有来源的到达质量超过此值时尝试扩容
    depth: int = 12  # 一次前向扩散最多展开的层数
    nearest_g: int = 3  # 粗层无直接来源时，最多借用几个相邻格点的规律
    interp_budget: int = 4  # 一次构造粗图最多插入的推测格点数
    point_witnesses: int = 2  # 每个新细格点最多保留几个有代表性的连续状态
    prune: float = 0.025  # 低于此值的普通非零位移分支停止扩散，保留终止锚点
    effect: float = 0.05  # 动作影响维度比例对应的成本系数
    effect_threshold: float = 0.5  # 某维变化至少多少个格长才计为受影响
    support_penalty: float = 0.1  # 粗层行为缺少其他直接来源支持时的成本系数
    law_tau: float = 0.25  # 规律相似度 exp(−总变差距离 / law_tau) 的尺度参数

    # C 网络、PUCT 与方向融合
    c_window: int = 9  # C 网络空间窗口的每维边长，奇数确保根点在正中间
    max_exp: int = 3  # 各维粗化指数的上限，3 表示格长最大为初始的 8 倍
    max_scales: int = 3  # 包含最细层。取 3 时一次决策最多选择两次粗化方向
    search_budget: int = 5  # 每次粗化经 PUCT 排序后最多保留几个候选方向
    fuse_score: float = 0.45  # 允许参与融合的最低分
    fuse_cos: float = 0.95  # 参与融合的方向两两之间的最低余弦相似度
    fuse_gap: float = 0.05  # 参与融合的方向与最高分之间允许的最大分差
    fuse_top_k: int = 3  # 融合方向数上限，符合条件的不足两个就选首位
    fuse_temperature: float = 0.06  # 温度越低，权重越集中在高分方向

    # 价值回归和真实轨迹结算
    value_iterations: int = 3  # 每次真实动作前，完整建链并从粗到细回传的次数
    value_fusion_p: float = 0.5  # 同尺度更新时保留旧 V 的比例，首次赋值不混入旧值
    layer_decay: float | None = None  # 链内每步的价值衰减系数，None 沿用环境 gamma
    scale_decay: float = 0.9  # 每跨一级，父格点 V 先乘此系数再传给细层
    evidence_rate: float = 0.25  # 真实证据越多，粗层估计的融合权重越低
    window: int = 4  # 每次结算最多包含几个真实动作，到达期限或终止时提前结算
    progress_weight: float = 0.5  # 计算进展时从新评分中扣除的旧评分比例

    # R137 每窗口抽查一次方向，旧实验显式关闭以恢复原有行为。
    paired_feedback: bool = True
    puct_exploration: float = 0.1  # 仅训练时探索，按成对收益差的量级设置

    # 探索与停滞保护
    # 发现的正锚点越多，探索奖励系数就越接近下限。
    beta_min: float = 0.005  # 探索奖励系数下限
    beta_max: float = 0.08  # 尚未发现正锚点时的探索奖励系数
    anchor_rate: float = 1.0  # 控制探索奖励随正锚点数增加而衰减的速度
    stall_steps: int = 2  # 真实评分连续几步未提高后才考虑脱困
    escape_regret: float = 0.05  # 脱困时可接受的最大 Q 损失
    escape_fail: float = 0.05  # 脱困候选在两组样本中都需满足的失败概率上限
    verify_unknown: bool = False  # 精确动力学下可选，执行前仅复核未知后继

    # 根动作覆盖。默认关闭两个新选项，便于按旧预算逐步回放历史轨迹。
    root_extra_iterations: int = 0  # 完成常规迭代后，最多再为未赋值后继补做几轮
    independent_interp: bool = False  # 每张粗图可独立使用 interp_budget 个插值点

    def __post_init__(self):
        if self.verify_unknown and self.use_b:
            raise ValueError("two-step verification requires exact dynamics")
        if self.c_window % 2 != 1 or self.c_window < 1:
            raise ValueError("c_window must be a positive odd integer")
        if not (2 <= self.samples <= self.sample_cap and 2 <= self.budget <= self.budget_cap):
            raise ValueError("sample and point budgets must be >= 2 and within their caps")
        if (
            self.window < 2
            or self.value_iterations < 2
            or self.warmup < (5 if self.use_b else 4)
        ):
            raise ValueError(
                "window and value_iterations must be >= 2 and warmup >= 4 (5 with B)"
            )
        if (
            min(
                self.depth,
                self.max_scales,
                self.max_exp,
                self.search_budget,
                self.point_witnesses,
                self.nearest_g,
                self.fuse_top_k,
                self.evidence_min,
                self.stall_steps,
            )
            < 1
            or self.interp_budget < 0
        ):
            raise ValueError("invalid iteration or search budget")
        for name, value in vars(self).items():
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
            if type(getattr(type(self), name)) is int and type(value) is not int:
                raise TypeError(f"{name} must be an integer")
        if (
            self.gaussian_sigma == 0
            or min(self.law_tau, self.fuse_temperature) <= 0
            or self.beta_min > self.beta_max
        ):
            raise ValueError("invalid sampling or exploration settings")
        if (
            self.prune >= 1
            or max(
                self.value_fusion_p,
                self.scale_decay,
                self.layer_decay or 0,
                self.offset_rate,
                self.progress_weight,
                self.fuse_score,
                self.fuse_cos,
                self.fuse_gap,
                self.omitted_limit,
                self.escape_fail,
            )
            > 1
        ):
            raise ValueError("invalid probability, weight or decay")


@dataclass(frozen=True)
class Config(FixedConfig):
    """默认逐轮搜索。旧的绝对回报训练仅用于历史复现。"""

    dynamic_scales: bool = True

    def __post_init__(self):
        super().__post_init__()
        if type(self.dynamic_scales) is not bool:
            raise TypeError("dynamic_scales must be a bool")


@dataclass(frozen=True)
class RiskConfig(Config):
    """R154。保持 R153 的预算和树身份。新增项只控制估计和执行风险。"""

    risk_weight: float = 0.45
    unknown_std: float = 0.06
    guard_horizon: int = 16

    def __post_init__(self):
        super().__post_init__()
        if not self.dynamic_scales or not self.paired_feedback or self.unknown_std <= 0:
            raise ValueError("use dynamic paired planning with positive unknown_std")


@dataclass(frozen=True)
class CrossConfig(RiskConfig):
    """R155 用第二组格内样本校正细层 Bellman 目标。沿用旧存档的形状与树键。"""

    cross_weight: float = 0.5
    guard_horizon: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.cross_weight > 1:
            raise ValueError("cross_weight must lie in [0,1]")


@dataclass(frozen=True)
class RankingConfig(CrossConfig):
    """R156。校正两侧采样偏差。冻结整回合的策略，结束后按轨迹排序。"""

    rank_scale: float = 0.001  # 收益差达到此值时采用一半最大权重
    rank_margin: float = 0.25
    rank_min: float = 1e-6
    probes: int = 3

    def __post_init__(self):
        super().__post_init__()
        if self.rank_scale <= self.rank_min or self.probes < 1:
            raise ValueError("expected rank_scale > rank_min and positive probes")


@dataclass(frozen=True)
class ReliableConfig(RankingConfig):
    """R161。三次比较包含主轨迹，另两次仅在环境副本上更换未来扰动。"""

    comparisons: int = 3

    def __post_init__(self):
        super().__post_init__()
        if self.comparisons < 2:
            raise ValueError("paired retesting requires at least two comparisons")

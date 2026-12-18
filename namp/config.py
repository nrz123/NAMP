"""正式规划参数。单次真实动作的迭代数与轨迹窗口的长度独立。"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Config:
    # 精度及局部采样
    seed: int = 73
    warmup: int = 40
    samples: int = 4
    sample_cap: int = 8
    gaussian_sigma: float = 1 / 6
    use_b: bool = False
    fit: bool = True
    evidence_min: int = 4
    offset_rate: float = 0.2

    # 按需建链及粗层外推
    budget: int = 14
    budget_cap: int = 18
    omitted_limit: float = 0.2
    depth: int = 12
    nearest_g: int = 3
    interp_budget: int = 4
    point_witnesses: int = 2
    prune: float = 0.025
    effect: float = 0.05
    effect_threshold: float = 0.5
    support_penalty: float = 0.1
    law_tau: float = 0.25

    # C 网络、PUCT 与方向融合
    c_window: int = 9
    max_exp: int = 3
    max_scales: int = 3
    search_budget: int = 5
    fuse_score: float = 0.45
    fuse_cos: float = 0.95
    fuse_gap: float = 0.05
    fuse_top_k: int = 3
    fuse_temperature: float = 0.06

    # 价值回归和真实轨迹结算
    value_iterations: int = 3
    value_fusion_p: float = 0.5
    layer_decay: float | None = None  # 默认沿用环境 gamma
    scale_decay: float = 0.9
    evidence_rate: float = 0.25
    window: int = 4
    progress_weight: float = 0.5

    # 探索与停滞保护
    beta_min: float = 0.005
    beta_max: float = 0.08
    anchor_rate: float = 1.0
    stall_steps: int = 2
    escape_regret: float = 0.05
    escape_fail: float = 0.05
    verify_unknown: bool = False  # 精确动力学下可选，执行前仅复核未知后继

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
            min(self.gaussian_sigma, self.law_tau, self.fuse_temperature) <= 0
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

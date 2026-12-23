"""自适应采样。两组样本独立扩容，同一点各动作共享同序的源样本。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .graph import FAIL, GOAL, event_of, move
from .models import distribution


@dataclass
class OffsetStats:
    mean: np.ndarray
    variance: np.ndarray


# 缓存按细格点组织。同格点内的连续状态编号 k 可以不同，共用同一批抽样起点。
def cell_key(planner, handle):
    return planner.boundary.point(handle), planner.c.samples, planner.c.gaussian_sigma


def row_key(planner, handle, action):
    # 代表动作和拟合动作在入口处均已由 action_key 量化。
    return cell_key(planner, handle), action


def label(planner, source, target):
    event = planner.boundary.event(target)
    # 先按连续后继判定成败，再量化为位移。同格点内也可能有一部分样本越过终止边界。
    anchor = GOAL if event == 1 else FAIL if event else None
    return move(source, planner.boundary.point(target), anchor), 1


def record_transition(planner, root, action, target):
    """执行后校正采样证据。方向网络和树的反馈另按窗口结算。"""
    sim = planner.boundary
    source = sim.point(root)
    actual = label(planner, source, target)
    direct = getattr(planner, "engine", None) == "direct"
    if direct:
        known = label(planner, source, planner.root_predictions[action]) == actual
        planner.root_predictions.clear()
    else:
        key = row_key(planner, root, action)
        samples = planner.raw.pop(key)
        known = any(label(planner, source, h) == actual for group in samples for h in group)
    planner.metrics["novel_outcomes"] += int(not known)
    if sim.b is not None:
        residual = sim.local(target) - sim.predict_local(root, action)
        n, old = planner.local_residual.get(key, (0, np.zeros_like(residual)))
        planner.local_residual[key] = (n + 1, (n * old + residual) / (n + 1))
        planner.metrics["local_deterministic_B_corrections"] += 1
    planner.source_visits[source] += 1
    # source_visits 计出发次数。相同的起点、动作和终点重复出现时只贡献一份独立记录。
    evidence = (root, action, target)
    if evidence not in planner.observed_transitions:
        planner.observed_transitions.add(evidence)
        planner.observations[source] += 1
    # 整格均匀分布始终覆盖整个格子，重复出发不会使样本向某个位置集中。
    if not direct and planner.c.gaussian_sigma is not None:
        _observe_offset(planner, source, sim.local(root))


def _observe_offset(planner, point, local):
    """仅用于旧高斯模式。按真实出发位置校正格内偏移。"""
    rate = planner.c.offset_rate
    if rate == 0:
        return
    # local 是连续格坐标，point 是最近整数坐标，两者差值描述真实起点在格子里的位置。
    offset = np.clip(np.asarray(local) - point, -0.5, 0.5)
    stats = planner.offsets.get(point)
    if stats is None:
        stats = OffsetStats(offset.copy(), np.full(planner.d, planner.c.gaussian_sigma**2))
        planner.offsets[point] = stats
    else:
        delta = offset - stats.mean
        stats.mean += rate * delta
        stats.variance = (1 - rate) * (stats.variance + rate * delta**2)
    if planner.source_visits[point] < planner.c.evidence_min:
        return
    # 清理全部使用旧源分布的行，包括零动作。真实记录与 B 残差仍有效。
    for cell in [c for c in planner.sample_banks if c[0] == point]:
        del planner.sample_banks[cell]
    for key in [k for k in planner.raw if k[0][0] == point]:
        del planner.raw[key]
    planner.metrics["source_recalibrations"] += 1


def _historical_offsets(planner, point, rng, size):
    """复现旧实验的截断高斯分布。默认的均匀采样不计算均值、方差或逆分布。"""
    from scipy.special import ndtr, ndtri

    mean, sigma = 0.0, planner.c.gaussian_sigma
    stats = planner.offsets.get(point)
    if stats is not None and planner.source_visits[point] >= planner.c.evidence_min:
        mean = stats.mean
        sigma = np.clip(np.sqrt(stats.variance), sigma / 4, 0.5)
    lo = ndtr((-0.5 - mean) / sigma)
    hi = ndtr((0.5 - mean) / sigma)
    return mean + sigma * ndtri(rng.uniform(lo, hi, size))


def bank(planner, k, count=None):
    """同一格点各动作共享源样本。估计组与验证组分开抽样，扩容只补齐各自的尾部。"""
    key = cell_key(planner, k)
    point, base, sigma = key
    old = planner.sample_banks.get(key, ((), ()))
    start = len(old[0])
    count = base if count is None else count
    if start >= count:
        return old

    # 种子只依赖训练流、格点及扩容起点，与动作的访问次序无关。
    token = (planner.c.seed, key) if not start else (planner.c.seed, key, start)
    seed = int.from_bytes(
        hashlib.blake2b(repr(token).encode(), digest_size=8).digest(), "little"
    )
    rng = np.random.default_rng(seed)
    sim = planner.boundary
    center = np.asarray(point, float)
    mode = "uniform" if sigma is None else "gaussian"
    splits = []
    for prefix in old:
        keys = list(prefix)
        attempts = 0
        while len(keys) < count:
            size = (count - len(keys), planner.d)
            attempts += size[0]
            if attempts > 128 * (count - start):
                raise ValueError("cell has no representable state samples")
            # 每一行是一个起点。以格长为单位，格点 i 的范围为 [i-0.5, i+0.5)。
            if sigma is None:
                batch = center + rng.uniform(-0.5, 0.5, size)
            else:
                batch = center + _historical_offsets(planner, point, rng, size)
            grid = getattr(sim, "grid", None)
            if grid is not None:
                # Draw within the effective fine box, including non-aligned
                # edge cells and axes already saturated at the finest scale.
                box = grid.box(point, (1,) * planner.d)
                low, high = sim.frame.local(box.lo), sim.frame.local(box.hi)
                batch = low + (batch - center + 0.5) * (high - low)
            for axis in sim.env.fixed_axes:
                batch[:, axis] = sim.local(k)[axis]  # 离散相位等维度保持原值
            # 映射回状态空间后仍须属于原格。无效位置只补抽缺口，不把它压到格子边缘。
            for local in batch:
                if grid is not None and grid.moving and grid.periodic:
                    local = sim.frame.local(grid.domain.wrap(sim.frame.physical(local)))
                if grid is not None and not grid.domain.contains(sim.frame.physical(local)):
                    planner.metrics[f"{mode}_chart_rejections"] += 1
                    continue
                handle = sim.realize(local)
                if handle is None or sim.point(handle) != point:
                    planner.metrics[f"{mode}_chart_rejections"] += 1
                    continue
                keys.append(handle)
        splits.append(tuple(keys))
    planner.metrics[f"{mode}_source_draws"] += 2 * (count - start)
    planner.metrics[f"{mode}_cells"] += int(start == 0)
    planner.sample_banks[key] = tuple(splits)
    return planner.sample_banks[key]


def suffix(planner, k, action, sources):
    key = row_key(planner, k, action)
    correction = planner.local_residual.get(key, (0, None))[1]
    result = []
    counter = "model_samples" if planner.boundary.b is not None else "oracle_samples"
    for source in sources:
        # 格内抽到的起点本身就可能在终止区，吸收样本留在原处。
        if planner.boundary.event(source):
            result.append(source)
        else:
            result.append(planner.boundary.transition(source, action, correction))
            planner.metrics[counter] += 1
    return result


def raw_row(planner, k, action):
    key = row_key(planner, k, action)
    if key not in planner.raw:
        planner.raw[key] = [
            suffix(planner, k, action, group[: planner.c.samples]) for group in bank(planner, k)
        ]
    return planner.raw[key]


def ensure(planner, k, action, count):
    """扩容行为和配对的零动作。缓存中更长的零动作只按对应前缀使用。"""
    sources = bank(planner, k, count)
    actions = [action]
    if planner.c.effect and any(action):
        actions.append((0.0,) * len(action))
    for a in actions:
        targets = raw_row(planner, k, a)
        for group, source in zip(targets, sources):
            if len(group) < count:
                group.extend(suffix(planner, k, a, source[len(group) : count]))


def impacts(planner, k, action, targets):
    """同一个源样本分别执行该动作和零动作，比较受影响的坐标比例。"""
    if not planner.c.effect or not any(action):
        return [0.0] * len(targets)
    zero = (0.0,) * len(action)
    # 对照组与当前动作共用起点。两组结果相减，可扣除环境自身运动造成的变化。
    neutral = raw_row(planner, k, zero)[0]
    if len(neutral) < len(targets):
        ensure(planner, k, zero, len(targets))
    local = planner.boundary.local
    return [
        float(np.mean(np.abs(local(y) - local(z)) >= planner.c.effect_threshold))
        for y, z in zip(targets, neutral)
    ]


def estimate(planner, k, action, source, *, fitted, with_validation=False):
    cfg = planner.c
    prepared = getattr(getattr(planner, "increment", None), "prepared", None)
    samples = None if not prepared else prepared.get((source, action))
    if samples is None:
        samples = raw_row(planner, k, action)
    labels, validation = [], []
    while True:
        if getattr(planner, "engine", "reference") == "reference":
            labels, validation = [
                [label(planner, source, target) for target in split] for split in samples
            ]
        else:
            # Append only the new suffix. Both splits share the lattice origin.
            from .matrix import label_batch

            n = len(labels)
            added = label_batch(planner.boundary, source, samples[0][n:] + samples[1][n:])
            half = len(added) // 2
            labels.extend(added[:half])
            validation.extend(added[half:])
        # 重复出现的 (位移或事件, 持续步数) 按频数合并。例如 4 次有 3 次向右，概率为 0.75。
        prob, holdout = distribution(labels), distribution(validation)
        n = len(labels)
        if n >= min(cfg.sample_cap, 2 * cfg.samples):
            break
        # 对有风险、接近目标、连续拟合或根点有分歧的行，优先追加一批复核。
        terminal = any(
            event_of(label) in (GOAL, FAIL) for label, _ in prob.keys() | holdout.keys()
        )
        root = planner.plan_root
        at_root = root is not None and planner.boundary.point(root) == source
        # 这里仅决定是否再抽样。两组样本分布有差异时仍可继续搜索粗化方向。
        priority = terminal or fitted or (at_root and len(prob.keys() | holdout.keys()) > 1)
        if not priority:
            break
        ensure(planner, k, action, min(2 * n, cfg.sample_cap))
        if len(samples[0]) <= n:
            raise RuntimeError("sampling failed to extend a transition row")
        planner.metrics["sample_refinements"] += 1
    planner.metrics["largest_split"] = max(n, planner.metrics["largest_split"])
    result = samples[0], labels, prob, holdout
    if with_validation:
        return (*result, samples[1], validation)
    return result

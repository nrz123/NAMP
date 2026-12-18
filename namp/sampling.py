"""自适应采样。两组样本独立扩容，同一点各动作共享同序的源样本。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .graph import FAIL, GOAL, event_of, move
from .models import distribution


@dataclass
class OffsetStats:
    mean: np.ndarray
    variance: np.ndarray


def cell_key(planner, handle):
    return planner.boundary.point(handle), planner.c.samples, float(planner.c.gaussian_sigma)


def row_key(planner, handle, action):
    # 代表动作和拟合动作在入口处均已由 action_key 量化。
    return cell_key(planner, handle), action


def label(planner, source, target):
    event = planner.boundary.event(target)
    anchor = GOAL if event == 1 else FAIL if event else None
    return move(source, planner.boundary.point(target), anchor), 1


def record_transition(planner, root, action, target):
    """执行后校正采样证据。方向网络和树的反馈另按窗口结算。"""
    sim = planner.boundary
    source = sim.point(root)
    key = row_key(planner, root, action)
    samples = planner.raw.pop(key)
    actual = label(planner, source, target)
    known = any(label(planner, source, h) == actual for group in samples for h in group)
    planner.metrics["novel_outcomes"] += int(not known)
    if sim.b is not None:
        residual = sim.local(target) - sim.b.predict(sim.local(root), np.asarray(action, float))
        n, old = planner.local_residual.get(key, (0, np.zeros_like(residual)))
        planner.local_residual[key] = (n + 1, (n * old + residual) / (n + 1))
        planner.metrics["local_deterministic_B_corrections"] += 1
    planner.source_visits[source] += 1
    evidence = (root, action, target)
    if evidence not in planner.observed_transitions:
        planner.observed_transitions.add(evidence)
        planner.observations[source] += 1
    observe(planner, source, sim.local(root))


def observe(planner, point, local):
    """每个实际出发状态只登记一次，绝不把实际目标当作高斯样本。"""
    rate = planner.c.offset_rate
    if rate == 0:
        return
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
    for cell in [c for c in planner.gaussian_banks if c[0] == point]:
        del planner.gaussian_banks[cell]
    for key in [k for k in planner.raw if k[0][0] == point]:
        del planner.raw[key]
    planner.metrics["source_recalibrations"] += 1


def bank(planner, k, count=None):
    """后续只追加样本，每次翻倍使用独立种子。"""
    key = cell_key(planner, k)
    point, base, sigma = key
    old = planner.gaussian_banks.get(key, ((), ()))
    start = len(old[0])
    count = base if count is None else count
    if start >= count:
        return old
    center = np.asarray(point, float)
    mean = 0.0
    stats = planner.offsets.get(point)
    if stats is not None and planner.source_visits[point] >= planner.c.evidence_min:
        mean = stats.mean
        sigma = np.clip(np.sqrt(stats.variance), sigma / 4, 0.5)
    token = (planner.c.seed, key) if not start else (planner.c.seed, key, start)
    seed = int.from_bytes(
        hashlib.blake2b(repr(token).encode(), digest_size=8).digest(), "little"
    )
    rng = np.random.default_rng(seed)
    lo = ndtr((-0.5 - mean) / sigma)
    hi = ndtr((0.5 - mean) / sigma)
    splits = []
    for prefix in old:
        keys = list(prefix)
        attempts = 0
        while len(keys) < count:
            attempts += 1
            if attempts > 128 * (count - start):
                raise ValueError("Gaussian cell has no representable state samples")
            u = mean + sigma * ndtri(rng.uniform(lo, hi, planner.d))
            local = center + u
            for axis in planner.boundary.env.fixed_axes:
                local[axis] = planner.boundary.local(k)[axis]
            handle = planner.boundary.realize(local)
            if handle is None or planner.boundary.point(handle) != point:
                planner.metrics["gaussian_chart_rejections"] += 1
                continue
            keys.append(handle)
        splits.append(tuple(keys))
    planner.metrics["gaussian_source_draws"] += 2 * (count - start)
    planner.metrics["gaussian_cells"] += int(start == 0)
    planner.gaussian_banks[key] = tuple(splits)
    return planner.gaussian_banks[key]


def suffix(planner, k, action, sources):
    key = row_key(planner, k, action)
    correction = planner.local_residual.get(key, (0, None))[1]
    result = []
    counter = "model_samples" if planner.boundary.b is not None else "oracle_samples"
    for source in sources:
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
            suffix(planner, k, action, group[: planner.c.samples])
            for group in bank(planner, k)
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
    neutral = raw_row(planner, k, zero)[0]
    if len(neutral) < len(targets):
        ensure(planner, k, zero, len(targets))
    local = planner.boundary.local
    return [
        float(np.mean(np.abs(local(y) - local(z)) >= planner.c.effect_threshold))
        for y, z in zip(targets, neutral)
    ]


def estimate(planner, k, action, source, *, fitted):
    cfg = planner.c
    samples = raw_row(planner, k, action)
    while True:
        labels, validation = [
            [label(planner, source, target) for target in split] for split in samples
        ]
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
        priority = terminal or fitted or (at_root and len(prob.keys() | holdout.keys()) > 1)
        if not priority:
            break
        ensure(planner, k, action, min(2 * n, cfg.sample_cap))
        if len(samples[0]) <= n:
            raise RuntimeError("sampling failed to extend a transition row")
        planner.metrics["sample_refinements"] += 1
    planner.metrics["largest_split"] = max(n, planner.metrics["largest_split"])
    return samples[0], labels, prob, holdout

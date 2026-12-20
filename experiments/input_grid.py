"""独立的同格异状态审计。冻结 R156 末态，枚举首个粗化方向和剩余扰动树。"""

import argparse
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.diverse import _save, read
from experiments.input_replay import PRIOR
from experiments.ranking import CFG, STREAMS, TASKS
from namp import search
from namp.feedback import fork
from namp.planner import Planner
from namp.training import _digest, _identity, _restore, _snapshot
from namp.trajectory import stage

CASES = (157101, 157102)
TASK_ORDER = ("servo", "pendulum", "drift", "thermal", "cascade", "buffer")


def prepare(task, group, case, remaining, side):
    """先按正常初态预热，再在同一坐标系中注入受控状态。两份规划器的历史均为空。"""
    env = TASKS[task][0](case)
    p = Planner(env, CFG)
    state = read(PRIOR / group / task / "learner.json.gz")
    n = _restore(p, state, _identity(p))
    assert _digest(_snapshot(p, _identity(p), n)) == _digest(state)
    p.branch += 1
    frame = p.boundary.frame
    # 在两个物理轴选取同一格内的对角点，方向正负随案例切换。时刻完全一致。
    env.steps = env.limit - remaining
    center = np.array(env.s)
    center[2] = env.steps
    center[:2] *= 0.5
    k = np.floor(frame.local(center) + 0.5)
    physical = frame.physical(k)
    for j in (0, 1):
        radius = env.bounds[j]
        h = frame.h[j]
        lo = max(-0.96 * radius, physical[j] - 0.45 * h)
        hi = min(0.96 * radius, physical[j] + 0.45 * h)
        assert lo < hi
        if task == "buffer":
            # 物理库存和产能只能取整。端点向格内收缩，不能生成无法到达的小数状态。
            lo, hi = np.ceil(lo), np.floor(hi)
            assert lo <= hi
        env.s[j] = hi if (side > 0) ^ (j == 1 and case % 2 == 0) else lo
    env.s[2] = env.steps
    assert not env.event(env.s)
    return p, _digest(state)


def first(p, index):
    """通过 Planner 自带的 alternative_level 接口只改一次参考方向。原先验、树和其余搜索均保留。"""
    original = search.choose_direction
    seen = {}

    def observe(planner, graph, chain):
        credit = original(planner, graph, chain)
        if seen:
            return credit
        options = search.candidates(planner, graph.exp)
        seen.update(
            matrix=credit.matrix.toarray().tolist(),
            heads=credit.heads.tolist(),
            choices=options.tolist(),
            policy=credit.direction.tolist(),
        )
        return replace(credit, reference=(index, options[index]))

    # 进程内临时指定备选。退出 with 即恢复，之后每次决策都由规划器自行选向。
    with patch.object(search, "choose_direction", observe):
        d = p.plan(alternative_level=0)
    assert d.credits[0].direction.tolist() == seen["choices"][index]
    return d, seen


def enumerate_tail(p, d, prob=1.0, actions=(), rewards=(), noise=()):
    """先完成当前步规划，再按真实冲击概率递归。每个未终止前缀只需规划一次。"""
    env = p.boundary.env
    assert all(a["search"] and a["priors"] == len(a["path"]) for a in d.passes)
    for z, weight in zip(env.shocks, env.probabilities, strict=True):
        # 保存当前决策票据。fork 连同票据复制，因此 execute 的一致性校验仍然有效。
        branch = fork(p)
        e = branch.boundary.env
        e.noise[e.steps] = z
        branch.execute(branch._decision_ticket)
        path = actions + (d.action,)
        pay = rewards + (stage(e),)
        shocks = noise + (z,)
        if e.event(e.s) or e.steps == e.limit:
            yield dict(prob=prob * weight, actions=path, rewards=pay, noise=shocks)
        else:
            yield from enumerate_tail(branch, branch.plan(), prob * weight, path, pay, shocks)


def job(spec):
    folder, t, g, c, h, side = spec
    p, sha = prepare(t, g, c, h, side)
    env = p.boundary.env
    record = dict(
        task=t,
        stream=g,
        case=c,
        remaining=h,
        side=side,
        state=env.s.tolist(),
        point=p.boundary.point(p.boundary.root()),
        width=p.h,
        source=sha,
    )
    branches = []
    for j in range(len(search.candidates(p, np.zeros(p.d, dtype=int)))):
        a = fork(p)
        d, seen = first(a, j)
        if not branches:
            record.update(seen)
        assert all(record[k] == v for k, v in seen.items())
        branches.append(list(enumerate_tail(a, d)))
    assert not p.C.updates
    record["branches"] = branches
    _save(folder / f"{t}_{g}_{c}_{side}.json.gz", record)
    print(
        t,
        g,
        c,
        h,
        side,
        len(seen["matrix"]),
        len({tr[0]["actions"][0] for tr in branches}),
        flush=True,
    )


def specs():
    return product(CASES, TASK_ORDER, STREAMS, (-1, 1))


def run(folder, workers, remaining):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(folder, t, g, c, remaining, s) for c, t, g, s in specs()]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--remaining", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    run(args.folder, args.workers, args.remaining)

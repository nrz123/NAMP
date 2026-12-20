"""高负荷前的同格测试。固定 A 流、每个候选的起点和六组共享未来冲击。"""

import argparse
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.diverse import _save
from experiments.input_grid import first, prepare
from namp.feedback import fork
from namp.trajectory import simulate, stage

# 从负荷变化前两步开始，使用相同参数，一直走到终止或时限。
REMAINING = {"thermal": 20, "drift": 22}
FRAME = 157201
TAPES = range(157301, 157307)
# 查看六组发现样本后锁定原策略、全表两个优胜方向和入围子集的另一优胜方向。
HOLDOUT = range(157501, 157513)
LOCKED = (2, 4, 5, 7)


def tape(env, seed):
    return np.random.default_rng(seed).choice(env.shocks, env.limit, p=env.probabilities)


def path(p, seed):
    branch = fork(p)
    env = branch.boundary.env
    env.noise = tape(env, seed)
    decision = branch._decision_ticket
    branch.execute(decision)
    reward = stage(env)
    tail = simulate(branch, None, None)
    assert not branch.C.updates
    return dict(
        seed=seed,
        actions=[decision.action, *tail["actions"]],
        rewards=[reward, *tail["rewards"]],
    )


def job(spec):
    folder, t, side, index, seeds = spec
    p, sha = prepare(t, "a", FRAME, REMAINING[t], side)
    env = p.boundary.env
    d, seen = first(p, index)
    assert len(seen["choices"]) == 10
    record = dict(
        task=t,
        index=index,
        side=side,
        state=env.s.tolist(),
        width=p.h,
        point=p.boundary.point(p.boundary.root()),
        source=sha,
        **seen,
        trials=[path(p, seed) for seed in seeds],
    )
    assert record["choices"][index] == d.credits[0].direction.tolist()
    _save(folder / f"{t}_{side}_{index}.json.gz", record)
    print(t, side, index, [len(r["actions"]) for r in record["trials"]], flush=True)


def run(folder, workers, confirm=False):
    folder.mkdir(parents=True, exist_ok=False)
    seeds = HOLDOUT if confirm else TAPES
    tasks = ("thermal",) if confirm else REMAINING
    indices = LOCKED if confirm else range(10)
    specs = [(folder, t, s, i, seeds) for i, t, s in product(indices, tasks, (-1, 1))]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, specs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.workers, args.confirm)

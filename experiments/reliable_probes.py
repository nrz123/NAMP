"""独立选向测试。固定续训前自然前缀、两个可选方向和共同扰动，控制后续策略相同。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import path
from experiments.input_trials import restore
from experiments.timing_trials import times
from namp.feedback import fork

CASES = range(161201, 161205)


def design(t, c):
    # 每项目两条流各出两例，轮次与时刻交叉安排，所有六项任务用相同规则。
    i = c - CASES.start
    step = times(t)[i // 2]
    iteration = (1, 2, 2, 1)[i]
    start = 1612000 + 100 * TASK_ORDER.index(t) + i * 2
    return "ab"[i % 2], step, iteration, [start, start + 1]


def probe(t, c):
    g, step, iteration, seeds = design(t, c)
    p, sha = restore(t, g, c, "learner")
    return compare(t, c, p, sha, g, step, iteration, seeds)


def compare(t, c, p, sha, g, step, iteration, seeds):
    """从给定冻结快照推进到自然状态，只干预一次粗化。"""
    env = p.boundary.env
    prefix = []
    for _ in range(step):
        d = p.plan()
        prefix.append(d.action)
        if p.execute(d):
            break
    row = dict(
        task=t,
        case=c,
        stream=g,
        source=sha,
        prefix=prefix,
        state=env.s.tolist(),
        iteration=iteration,
    )
    if env.event(env.s):
        return row
    alt = fork(p)
    d = p.plan()
    assert d.passes[iteration - 1]["priors"] > 0
    k = sum(r["priors"] for r in d.passes[: iteration - 1])
    credit = d.credits[k]
    chosen = alt.plan(alternative_level=k).credits[k]
    assert (chosen.direction == credit.alternative().direction).all()
    assert (credit.matrix != chosen.matrix).nnz == 0
    row.update(
        matrix=credit.matrix.toarray(),
        heads=credit.heads.tolist(),
        target=credit.target.tolist(),
        other=chosen.target.tolist(),
        picked=credit.direction.tolist(),
        alternate=chosen.direction.tolist(),
        main=[path(p, s) for s in seeds],
        alt=[path(alt, s) for s in seeds],
    )
    return row


def job(spec):
    folder, t, c = spec
    r = probe(t, c)
    _save(folder / f"{t}_{c}.json.gz", r)
    print(t, c, "main" in r, flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, [(folder, t, c) for c in CASES for t in TASK_ORDER]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers)

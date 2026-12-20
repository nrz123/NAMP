"""R160。自然前缀到达后，在固定轮次或固定层级做单次配对干预。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import path
from experiments.input_trials import START, restore
from experiments.ranking import ARCHIVE as PRIOR
from experiments.ranking import CFG, TASKS
from namp.feedback import fork

ARCHIVE = PRIOR.parent / "portability160"
CASES = range(160101, 160105)
PHASES = ("early", "middle", "late")


def times(task):
    limit = TASKS[task][0].limit
    return (limit // 6, START[task], limit - 8)


def seeds(task, case, phase):
    group = (case - CASES.start) * len(TASK_ORDER) + TASK_ORDER.index(task)
    base = 1600000 + 10 * group + 2 * PHASES.index(phase)
    return [base, base + 1]


def slots(counts):
    """按实际搜索次数定位，不假设每轮一定会选满三级。无追加轮时不重复第三轮。"""
    offset = 0
    for i, count in enumerate(counts, 1):
        for j in range(1, count + 1):
            if i == 2 or (j == 1 and i in (1, 3, len(counts))):
                yield i, j, offset + j - 1
        offset += count


def describe(d):
    return [p["priors"] for p in d.passes]


def probe(p, shocks):
    """保留正常规划的首选，用核心自带的 alternative_level 改选同节点的对照。"""
    base = fork(p)
    d = base.plan()
    counts = describe(d)
    assert sum(counts) == len(d.credits) and len(counts) >= CFG.value_iterations
    result = dict(counts=counts, base=[path(base, z) for z in shocks], pairs=[])
    for i, j, k in slots(counts):
        c = d.credits[k]
        if c.reference is None:
            continue
        alt = fork(p)
        other = alt.plan(alternative_level=k)
        # 只要求干预前相同，后续迭代与补点均由原规划器决定。
        assert describe(other)[: i - 1] == counts[: i - 1]
        assert all(
            (u.direction == v.direction).all()
            for u, v in zip(d.credits[:k], other.credits[:k], strict=True)
        )
        a = other.credits[k]
        assert (a.direction == c.reference[1]).all() and (a.direction != c.direction).any()
        assert (a.matrix != c.matrix).nnz == 0 and a.target[c.reference[0]] == 1
        result["pairs"].append(
            dict(
                iteration=i,
                level=j,
                index=k,
                picked=c.direction.tolist(),
                alternate=a.direction.tolist(),
                entries=len(c.features.entries),
                counts=describe(other),
                paths=[path(alt, z) for z in shocks],
            )
        )
    return result


def job(spec):
    folder, task, case, phase = spec
    key = f"{task}_{case}_{phase}"
    g = "a" if case % 2 else "b"
    planner, sha = restore(task, g, case, "learner")
    env = planner.boundary.env
    prefix = []
    step = times(task)[PHASES.index(phase)]
    for _ in range(step):
        d = planner.plan()
        prefix.append(d.action)
        if planner.execute(d):
            break
    row = dict(
        task=task,
        case=case,
        stream=g,
        phase=phase,
        source=sha,
        step=step,
        prefix=prefix,
        state=env.s.tolist(),
    )
    if not env.event(env.s):
        row.update(probe(planner, seeds(task, case, phase)))
    assert not planner.C.updates and not planner.explore and env.s.tolist() == row["state"]
    _save(folder / f"{key}.json.gz", row)
    paths = row.get("base", []) + [p for x in row.get("pairs", []) for p in x["paths"]]
    print(key, len(prefix), len(paths), sum(len(p["actions"]) for p in paths), flush=True)


def specs():
    # 交错长短工作项，先发较早的状态，避免长分支在队尾等待。
    return [(t, c, p) for p in PHASES for c in CASES for t in TASKS]


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, [(folder, *x) for x in specs()]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    run(args.folder, args.workers)

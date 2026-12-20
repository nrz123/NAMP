"""只读 R156 存档。逐步恢复 C 真正看到的训练输入，在内存中核对每次更新的摘要。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save, read
from experiments.ranking import ARCHIVE as PRIOR
from experiments.ranking import CFG, STREAMS, TASKS
from namp.planner import Planner
from namp.training import _digest, _identity, _restore, _snapshot

ARCHIVE = PRIOR.parent / "portability157"


def trace(task, group, on_start=None):
    source = PRIOR / group / task
    state = read(source / "start.json.gz")
    rows = []
    for case, log in zip(STREAMS[group], read(source / "train.json.gz"), strict=True):
        env = TASKS[task][0](case)
        p = Planner(env, CFG)
        identity = _identity(p)
        n = _restore(p, state, identity)
        info = log["training"]
        assert _digest(_snapshot(p, identity, n)) == info["before"]["state_sha256"]
        if on_start is not None:
            on_start(case, state)
        p.branch += 1
        p.explore = True
        (window,) = log["windows"]
        by_step = {r["step"]: r for r in window["pairs"]}
        pending = []
        for i, s in enumerate(window["steps"]):
            d = p.plan()
            assert [a["path"] for a in d.passes] == s["paths"] and list(d.action) == s["action"]
            if i in by_step:
                pair = by_step[i]
                level = pair["level"]
                credit = d.credits[level]
                alt = credit.alternative()
                assert credit.direction.tolist() == pair["direction"]
                assert alt.direction.tolist() == pair["alternative"]
                j = level
                for iteration, path in enumerate(s["paths"]):
                    if j < len(path):
                        break
                    j -= len(path)
                row = dict(
                    task=task,
                    stream=group,
                    case=case,
                    step=i,
                    state=env.s.tolist(),
                    iteration=iteration,
                    depth=j,
                    level=level,
                    heads=credit.heads.tolist(),
                    matrix=credit.matrix.toarray().tolist(),
                    target=credit.target.tolist(),
                    other=alt.target.tolist(),
                    direction=pair["direction"],
                    alternative=pair["alternative"],
                    gap=pair["gap"],
                    gaps=pair["gaps"],
                )
                rows.append(row)
                pending.append((credit, pair["gap"]))
            p.execute(d)
            assert env.s.tolist() == s["state"]
        # 同一回合的所有输入读取完毕后才使用原始标签。无需把副本的记忆带回主分支。
        for credit, gap in pending:
            reward = max(-1.0, min(1.0, gap / 2)) if abs(gap) > CFG.rank_min else 0.0
            credit.node.update(credit.target, reward)
            credit.node.update(credit.alternative().target, -reward)
            p.C.rank_pair(credit, gap, CFG)
        assert p.C.updates == window["updates"]
        state = _snapshot(p, identity, n)
        assert _digest(state) == info["after"]["state_sha256"]
        print("verified", task, group, case, len(pending), flush=True)
    assert _digest(state) == _digest(read(source / "learner.json.gz"))
    return rows


def job(spec):
    folder, t, g = spec
    _save(folder / f"{t}_{g}.json.gz", trace(t, g))


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [
        (folder, t, g)
        for t in ("servo", "pendulum", "drift", "thermal", "cascade", "buffer")
        for g in STREAMS
    ]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.folder, args.workers)

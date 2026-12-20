"""独立于闭环评测的单次决策与方向偏好探针。求解器只出现在离线审计中。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.diverse import _save
from experiments.learning import BASE, CFG, TASKS, decision
from namp.feedback import fork, rollout
from namp.planner import Planner
from namp.training import training_session

# 固定状态覆盖高峰前、中、后，不依据估计误差筛选。
PROBES = [
    (x, y, t)
    for t in (0, 5, 8, 9, 10, 12, 15, 20)
    for x in (-10, -3, 3, 10)
    for y in (-3, 0, 3)
]
PREFERENCE = range(155201, 155217)


def estimate(folder, state):
    root = folder / "a" / "buffer"
    result = dict(state=state)
    for name, cfg in [("base", BASE), ("cross", CFG)]:
        env = TASKS["buffer"][0](155301)
        env.s = np.asarray(state, float)
        env.steps = state[2]
        planner = Planner(env, cfg)
        with (
            TemporaryDirectory() as tmp,
            training_session(planner, Path(tmp) / "eval.gz", source=root / "start.json.gz") as (
                info,
                _,
            ),
        ):
            _, row = decision(planner, cfg)
            result[name] = row
            result["source"] = info["before"]["state_sha256"]
            assert info["loaded"] and not planner.C.updates
    return result


def preference(folder, t, c):
    """相同初态和冲击下，仅替换一次精度选择。参考策略固定为 A 起点。"""
    env = TASKS[t][0](c)
    p = Planner(env, CFG)
    root = folder / "a" / t
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=root / "start.json.gz") as (info, _),
    ):
        p.branch += 1
        other = fork(p)
        d = p.plan()
        indices = [i for i, credit in enumerate(d.credits) if credit.reference is not None]
        level = indices[(c - PREFERENCE.start) % len(indices)]
        first = d.credits[level]
        second = first.alternative()
        p.execute(d)
        score, tail, _ = rollout(p, CFG.window)
        alternative, actions, _ = rollout(other, CFG.window, level, second.direction.tolist())
        assert not p.C.updates and not other.C.updates
        return dict(
            task=t,
            case=c,
            source=info["before"]["state_sha256"],
            level=level,
            paths=[s["path"] for s in d.passes],
            matrix=first.matrix.toarray(),
            heads=first.heads.tolist(),
            target=first.target.tolist(),
            other=second.target.tolist(),
            actions=[d.action, *tail],
            alternative=actions,
            score=score,
            baseline=alternative,
        )


def job(args):
    folder, kind, spec = args
    if kind == "value":
        result = estimate(folder, PROBES[spec])
        name = str(spec)
    else:
        result = preference(folder, *spec)
        name = "%s_%d" % spec
    _save(folder / f"{kind}_{name}.json.gz", result)
    print(kind, name, flush=True)


def run(folder, workers):
    jobs = [(folder, "value", i) for i in range(len(PROBES))]
    jobs.extend((folder, "preference", (t, c)) for c in PREFERENCE for t in TASKS)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.folder, args.workers)

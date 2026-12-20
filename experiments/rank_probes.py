"""留出测试。跨时间比较固定方向对，并从相同存档重算库存底层动作价值。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.diverse import _save
from experiments.learning import decision
from experiments.probes import PROBES
from experiments.ranking import CFG, PREFERENCE, PRIOR, TASKS
from namp.feedback import fork
from namp.planner import Planner
from namp.training import training_session
from namp.trajectory import select, simulate, stage


def estimate(folder, state):
    row = dict(state=state)
    source = folder / "a/buffer/start.json.gz"
    for label, cfg in [("cross", PRIOR), ("symmetric", CFG)]:
        env = TASKS["buffer"][0](156301)
        env.s, env.steps = np.array(state, float), state[2]
        p = Planner(env, cfg)
        with (
            TemporaryDirectory() as tmp,
            training_session(p, Path(tmp) / "eval.gz", source=source) as (info, _),
        ):
            _, row[label] = decision(p, cfg)
            row["source"] = info["before"]["state_sha256"]
    return row


def preference(folder, t, c):
    """参考策略按种子交替来自 A/B 续训前。收集方向对和两条完整轨迹，不使用续训结果。"""
    index = c - PREFERENCE.start
    g = "ab"[index % 2]
    source = folder / g / t / "start.json.gz"
    env = TASKS[t][0](c)
    p = Planner(env, CFG)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=source) as (info, _),
    ):
        p.branch += 1
        other = fork(p)
        d = p.plan()
        level, chosen = select(d, index)
        p.execute(d)
        reward = stage(env)
        main = simulate(p, None, None)
        main["actions"].insert(0, d.action)
        main["rewards"].insert(0, reward)
        main["calls"] = env.calls - CFG.warmup - len(env.actions)
        alt = simulate(other, level, chosen)
        assert not p.C.updates and not other.C.updates
        return dict(
            task=t,
            case=c,
            origin=g,
            source=info["before"]["state_sha256"],
            level=level,
            matrix=chosen.matrix.toarray(),
            heads=chosen.heads.tolist(),
            target=chosen.target.tolist(),
            other=chosen.alternative().target.tolist(),
            main=main,
            alt=alt,
        )


def job(args):
    folder, kind, spec = args
    if kind == "value":
        row = estimate(folder, PROBES[spec])
        name = str(spec)
    else:
        row = preference(folder, *spec)
        name = "%s_%d" % spec
    _save(folder / f"{kind}_{name}.json.gz", row)
    print(kind, name, flush=True)


def run(folder, workers):
    jobs = [(folder, "value", i) for i in range(len(PROBES))]
    jobs.extend((folder, "preference", (t, c)) for c in PREFERENCE for t in TASKS)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers)

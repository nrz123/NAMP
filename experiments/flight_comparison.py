"""R144 固定新赛道上的完整 NAMP 和单尺度对照。独立保存每条轨迹，便于断点接续。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.continuation import read
from experiments.flight_clearance import group_of, setup, trials
from namp.planner import Planner
from namp.training import _save, _summary, training_session

SOURCE = trials.ROOT / "navigation142/142009/learner.json.gz"
CASES = range(144101, 144125)
PLANNERS = ("namp", "single")
SAMPLERS = ("cem96", "cem960", "mppi96", "mppi960")


def environment(case, arm):
    env, cfg = setup(case, group_of(case), "lag36")
    return env, replace(cfg, max_scales=1) if arm == "single" else cfg


def plan(case, arm):
    env, cfg = environment(case, arm)
    result = env.description()
    p = Planner(env, cfg)
    steps = []
    calls = 0  # 首步计入预热。
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=SOURCE) as (info, _),
    ):
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % cfg.window == 0:
                p.branch += 1
            d = p.plan()
            p.execute(d)
            path = d.passes[0]["path"]
            assert len(path) == cfg.max_scales - 1
            assert all(v["path"] == path for v in d.passes)
            total = env.calls - env.steps
            steps.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    scales=path,
                    iterations=len(d.passes),
                    calls=total - calls,
                )
            )
            calls = total
        visits = sum(float(n.visits.sum()) for n in p.tree.values())
        assert info["loaded"] and not p.C.updates and visits == info["before"]["visits"]
        assert info["before"] == _summary(read(SOURCE))
    return dict(
        result,
        name="lag36",
        arm=arm,
        steps=steps,
        calls=calls,
        outcome=env.outcome(env.s),
        source=info["before"]["state_sha256"],
    )


def job(spec):
    folder, case, arm = spec
    path = folder / f"{arm}_{case}.json.gz"
    if path.exists():
        r = read(path)
        assert r["case"] == case and r["arm"] == arm
        if arm in PLANNERS:
            assert r["source"] == _summary(read(SOURCE))["state_sha256"]
        return
    if arm in PLANNERS:
        r = plan(case, arm)
    else:
        from experiments.shooting import simulate

        r = simulate(case, arm)
    _save(path, r)
    print(case, arm, r["outcome"], len(r["steps"]), r["calls"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--arms", nargs="+", choices=PLANNERS + SAMPLERS, default=PLANNERS + SAMPLERS
    )
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    jobs = [(args.folder, i, arm) for arm in dict.fromkeys(args.arms) for i in CASES]
    # 每条轨迹结束后释放细格点历史，长赛道之间不共享可变规划状态。
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs, chunksize=1))

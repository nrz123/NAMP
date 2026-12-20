"""对 R151 主分支首次失去可行延续的动作，重建全部历史后再查询精确标签。"""

import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.diverse import search
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import feasible
from experiments.bounded import ARCHIVE, TASKS, TEST
from experiments.diverse import CFG, read
from namp.planner import Planner
from namp.training import training_session


def replan(spec):
    folder, row = spec
    task, case, k = row["task"], int(row["case"]), int(row["first_loss"])
    env = TASKS["a"][task][0](case)
    parent = folder / "a" / task
    record = read(parent / "after.json.gz")[case - TEST.start]
    planner = Planner(env, CFG)
    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "temp.gz", source=parent / "learner.json.gz") as (
            info,
            _,
        ),
    ):
        assert info["before"]["state_sha256"] == record["source"]
        for i in range(k):
            if i % CFG.window == 0:
                planner.branch += 1
            d = planner.plan()
            saved = record["path"][i]
            assert list(d.action) == saved["action"] and d.passes[0]["path"] == saved["path"]
            if i + 1 < k:
                planner.execute(d)
                assert env.s.tolist() == saved["state"]
        # 不对规划器注入标签。此处从同一连续状态考察每个候选的真实后继。
        assert feasible(env, env.s, env.limit - env.steps)
        greedy = tuple(search(env, env.s, 1)[1])
        options = []
        for (u, q), missing in zip(d.candidates, d.passes[-1]["missing"], strict=True):
            target = env.predict(env.s, u)
            viable = feasible(env, target, env.limit - k)
            options.append(
                dict(
                    task=task,
                    case=case,
                    step=k,
                    action=u[0],
                    q=q,
                    missing=missing,
                    stage=env.event(target) or env.waypoint_reward(target),
                    viable=int(viable),
                    selected=int(d.action == u),
                    greedy=int(u == greedy),
                    representative=int(u in planner.actions),
                )
            )
        assert sum(o["greedy"] for o in options) == 1
        assert not any(o["selected"] and o["viable"] for o in options)
        return options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    with (args.folder / "episodes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["phase"] == "a" and r["first_loss"]]
    with get_context("spawn").Pool(args.workers) as pool:
        groups = pool.map(replan, [(args.folder, r) for r in rows], chunksize=1)
    verify_csv(args.folder, "roots", [o for g in groups for o in g], args.pack)
    print("verified", len(groups), "critical decisions")

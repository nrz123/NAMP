"""重建 R149 失败前的整个规划历史，在关键步记录根动作估值及精确可行标签。"""

import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import feasible
from experiments.diverse import CFG, read
from experiments.horizons import ARCHIVE as PREVIOUS
from experiments.horizons import TASKS, TEST
from namp.planner import Planner
from namp.training import training_session

ARCHIVE = PREVIOUS.parent / "portability150"


def at_loss(row):
    task, case, k = row["task"], int(row["case"]), int(row["step"])
    folder = PREVIOUS / task
    old = read(folder / "after.json.gz")[case - TEST.start]
    env = TASKS[task][0](case)
    p = Planner(env, CFG)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=folder / "learner.json.gz") as (
            info,
            _,
        ),
    ):
        assert info["before"]["state_sha256"] == old["source"]
        for i in range(k):
            if i % CFG.window == 0:
                p.branch += 1
            d = p.plan()
            step = old["path"][i]
            assert list(d.action) == step["action"] and d.passes[0]["path"] == step["path"]
            if i + 1 < k:
                p.execute(d)
                assert env.s.tolist() == step["state"]
        # 标签仅在最后一次 plan 返回以后计算，不参与动作选择。
        options = []
        for j, ((action, q), missing) in enumerate(
            zip(d.candidates, d.passes[-1]["missing"], strict=True)
        ):
            y = env.predict(env.s, action)
            options.append(
                dict(
                    task=task,
                    case=case,
                    step=k,
                    action=action[0],
                    representative=int(action in p.actions),
                    q=q,
                    missing=missing,
                    raw_q=q + p.layer_decay * missing,
                    viable=int(feasible(env, y, env.limit - k)),
                    selected=int(d.action == action),
                    order=j,
                )
            )
        assert {o["action"] for o in options if o["representative"] and o["viable"]} == set(
            json.loads(row["choices"])
        )
        assert not any(o["selected"] and o["viable"] for o in options)
        return options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    with (PREVIOUS / "alternatives.csv").open() as f:
        rows = list(csv.DictReader(f))
    with get_context("spawn").Pool(args.workers) as pool:
        groups = pool.map(at_loss, rows, chunksize=1)
    args.folder.mkdir(exist_ok=True, parents=True)
    verify_csv(args.folder, "critical", [o for g in groups for o in g], args.pack)
    print("verified", len(groups), "critical decisions")

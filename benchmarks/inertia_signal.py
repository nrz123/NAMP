"""独立重放 R145 首个决策，定位根格采样与细图正锚点的信号差异。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.inertia_exact import solve
from experiments.inertia import ARCHIVE, CASES, FULL, TRAIN, H, environment, group, read
from namp import sampling
from namp.coordinates import shift
from namp.graph import FAIL, GOAL, event_of
from namp.planner import Planner
from namp.training import training_session

SOURCE = ARCHIVE / str(TRAIN[-1]) / "learner.json.gz"
RESULT = ARCHIVE.parent / "navigation146"


def union_values(planner):
    """合并单次决策所有已试算的细层行。含拟合动作，图外、剪枝和停止质量取零。"""
    v, reach = {}, {}
    gamma = planner.gamma
    for _ in range(H):
        scores, chances = {}, {}
        nv, nr = {}, {}
        for key, row in planner.row_cache.items():
            src = key[0]
            q, prob = 0.0, 0.0
            for (lab, h), mass in row.prob.items():
                assert h == 1
                event = event_of(lab)
                if event == GOAL:
                    q += mass
                    prob += mass
                elif event == FAIL:
                    q -= mass
                elif event is None:
                    dest = shift(src, lab[1])
                    q += mass * v.get(dest, 0.0)
                    prob += mass * reach.get(dest, 0.0)
            scores[key] = gamma * q
            chances[key] = prob
            nv[src] = max(nv.get(src, -1.0), scores[key])
            nr[src] = max(nr.get(src, 0.0), prob)
        v, reach = nv, nr
    return scores, chances


def audit_case(spec):
    case, first = spec
    env = environment(case)
    p = Planner(env, FULL)
    samples = {}
    original = sampling.estimate

    def trace(planner, k, action, source, *, fitted):
        result = original(planner, k, action, source, fitted=fitted)
        if not fitted and source == planner.boundary.point(planner.plan_root):
            # 记录生成概率行时已使用的前缀，避免后来零动作配对扩容改变样本数。
            bank = planner.sample_banks[sampling.cell_key(planner, k)]
            samples[action] = bank[0][: len(result[0])]
        return result

    with TemporaryDirectory() as tmp, training_session(p, Path(tmp) / "snap.gz", source=SOURCE):
        p.branch += 1
        with patch.object(sampling, "estimate", trace):
            d = p.plan()
    assert env.calls == first["calls"] and list(d.action) == first["action"]
    assert d.passes[0]["path"] == first["path"]
    assert len(d.candidates) == len(first["candidates"])
    for (a, q), (b, value) in zip(d.candidates, first["candidates"]):
        assert list(a) == b and abs(q - value) < 1e-12
    scores, chances = union_values(p)
    root = p.boundary.point(d.root)
    replica = environment(case)
    output = []
    for j, (act, score) in enumerate(d.candidates[: len(env.actions)]):
        exact = solve(env, act, H, "bound")[0]
        cell = []
        for handle in samples[act]:
            replica.s = p.boundary._states[handle].copy()
            event = replica.event(replica.s)
            cell.append(replica.gamma * event if event else solve(replica, act, H, "bound")[0])
        key = (root, act, False)
        output.append(
            dict(
                case=case,
                group=group(case),
                index=j,
                exact=exact,
                sources=len(cell),
                positive=sum(x > 0 for x in cell),
                cell=float(np.mean(cell)),
                reach=chances[key],
                union=scores[key],
                estimated=score,
                missing=d.passes[-1]["missing"][j],
                selected=int(act == d.action),
            )
        )
    return output


def audit(folder, workers, pack):
    episodes = read(ARCHIVE / "full.json.gz")
    assert [r["case"] for r in episodes] == list(CASES)
    jobs = [(r["case"], r["steps"][0]) for r in episodes]
    with get_context("spawn").Pool(workers) as pool:
        rows = [r for batch in pool.imap(audit_case, jobs) for r in batch]
    verify_csv(folder, "signal", rows, pack)
    for group_name in ("all", "approach", "flank", "brake"):
        keep = [
            r
            for r in rows
            if r["exact"] > 0 and (group_name == "all" or r["group"] == group_name)
        ]
        print(
            group_name,
            len(keep),
            {
                k: sum(r[k] > 0 for r in keep)
                for k in ("positive", "cell", "reach", "union", "estimated")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.workers, args.pack)

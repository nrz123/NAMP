"""对新测试集主分支的可解失败，固定至关键动作前，检查同状态的一步贪心。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.diverse import search
from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.horizon_lp import feasible, first_loss
from benchmarks.horizons import reference
from experiments.diverse import CFG, read
from experiments.preview import ARCHIVE, TASKS, TEST
from namp.planner import Planner
from namp.sampling import row_key
from namp.training import training_session


def diagnose(make, r):
    env = make(r["case"])
    path = r["path"]
    if not env.event(path[-1]["state"]) or not reference(r["task"], r["case"])["feasible"]:
        return None
    k, forced = first_loss(env, path)
    for step in path[: k - 1]:
        check_state(env, step)
    actual = path[k - 1]["action"]
    target = env.predict(env.s, actual)
    assert not feasible(env, target, env.limit - k)
    # 从完全相同的物理状态起步，先比较首动作，再真实执行滚动贪心到终止。
    _, greedy = search(env, env.s, 1)
    other = env.step(greedy)
    keep = feasible(env, other, env.limit - k)
    while not env.event(env.s) and env.steps < env.limit:
        env.step(search(env, env.s, 1)[1])
    safe = int(not env.event(env.s))
    assert not safe or keep
    return dict(
        task=r["task"],
        case=r["case"],
        step=k,
        forced_by=forced,
        actual=actual[0],
        greedy=float(greedy[0]),
        actual_score=env.score(target),
        greedy_score=env.score(other),
        keeps_feasible=int(keep),
        greedy_finish=safe,
    )


def audit(folder):
    for task, (make,) in TASKS.items():
        batch = read(folder / "a" / task / "after.json.gz")
        for r, c in zip(batch[: len(TEST)], TEST, strict=True):
            assert (r["task"], r["case"]) == (task, c)
            row = diagnose(make, r)
            if row:
                yield row


def recheck(spec):
    """重放至丧失可行性时刻，核对最终动作的格内样本和精确后继。"""
    folder, row = spec
    task, case, k = row["task"], row["case"], row["step"]
    root = folder / "a" / task
    record = read(root / "after.json.gz")[case - TEST.start]
    env = TASKS[task][0](case)
    p = Planner(env, CFG)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=root / "learner.json.gz") as (
            info,
            _,
        ),
    ):
        assert info["before"]["state_sha256"] == record["source"]
        for i in range(k):
            if i % CFG.window == 0:
                p.branch += 1
            d = p.plan()
            saved = record["path"][i]
            assert list(d.action) == saved["action"] and d.passes[0]["path"] == saved["path"]
            if i + 1 < k:
                p.execute(d)
                assert env.s.tolist() == saved["state"]
        groups = p.raw[row_key(p, d.root, d.action)]
        risks = [sum(p.boundary.event(v) < 0 for v in group) / len(group) for group in groups]
        q = dict(d.candidates)
        actual_fail = int(env.event(env.predict(env.s, d.action)) < 0)
        assert actual_fail == int(row["forced_by"] == 1)
        return dict(
            task=task,
            case=case,
            step=k,
            actual_fail=actual_fail,
            samples=len(groups[0]),
            risk=risks[0],
            holdout_risk=risks[1],
            actual_q=q[d.action],
            greedy_q=q[(row["greedy"],)],
            missing=d.verification["unknown"],
            checks=d.verification["calls"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows = list(audit(args.folder))
    verify_csv(args.folder, "recovery", rows, args.pack)
    with get_context("spawn").Pool(args.workers) as pool:
        checks = pool.map(recheck, [(args.folder, r) for r in rows], chunksize=1)
    verify_csv(args.folder, "sample_risk", checks, args.pack)

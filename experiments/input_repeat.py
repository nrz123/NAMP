"""对历史伺服冲突进行事后扰动复测。每个状态保留真实前缀和当时的学习参数。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import _save, read
from experiments.input_peak import tape
from experiments.input_replay import PRIOR, trace
from experiments.ranking import CFG, STREAMS, TASKS
from namp.feedback import fork
from namp.planner import Planner
from namp.training import _digest, _identity, _restore
from namp.trajectory import contrast, simulate

SELECTED = {156031: 5, 156036: 18}
SEEDS = range(157401, 157413)


def checkpoints(folder):
    def save(case, state):
        if case in SELECTED:
            _save(folder / f"prefix_{case}.json.gz", state)

    trace("servo", "b", save)


def job(args):
    folder, case, seeds = args
    state = read(folder / f"prefix_{case}.json.gz")
    env = TASKS["servo"][0](case)
    p = Planner(env, CFG)
    log = read(PRIOR / "b/servo/train.json.gz")[STREAMS["b"].index(case)]
    assert _digest(state) == log["training"]["before"]["state_sha256"]
    _restore(p, state, _identity(p))
    p.explore = True
    p.branch += 1
    w = log["windows"][0]
    start = SELECTED[case]
    target = next(pair for pair in w["pairs"] if pair["step"] == start)
    for s in w["steps"][:start]:
        d = p.plan()
        assert list(d.action) == s["action"]
        p.execute(d)
    level = target["level"]
    credit = fork(p).plan().credits[level]
    assert credit.direction.tolist() == target["direction"]
    assert credit.alternative().direction.tolist() == target["alternative"]
    for seed in seeds:
        main, alt = fork(p), fork(p)
        if seed:
            for branch in (main, alt):
                branch.boundary.env.noise[start:] = tape(env, seed)[: env.limit - start]
        a = simulate(main, None, None)
        b = simulate(alt, level, credit)
        _, gaps, gap = contrast(
            a["rewards"], b["rewards"], env.limit - start, env.gamma, CFG.window
        )
        if not seed:
            assert gap == target["gap"]
        row = dict(case=case, step=start, seed=seed, main=a, alt=b, gap=gap, gaps=gaps)
        _save(folder / f"repeat_{case}_{seed}.json.gz", row)
        print("repeat", case, seed, gap, flush=True)


def run(folder, workers):
    # 每组种子只需重建一次前缀。0 表示原始噪声。
    jobs = [(folder, c, [0, *SEEDS][i::workers]) for c in SELECTED for i in range(workers)]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--prefixes", action="store_true")
    args = parser.parse_args()
    if args.prefixes:
        checkpoints(args.folder)
    else:
        run(args.folder, args.workers)

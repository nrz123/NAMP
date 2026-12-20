"""R159。原 48 点更换扰动，另沿新回合走到预定步，逐个干预第二轮首次粗化。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.diverse import _save, read
from experiments.input_features import ARCHIVE as PRIOR
from experiments.input_features import inspect_chain
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import path
from experiments.input_trials import CASES, START, restore
from experiments.ranking import CFG
from namp import search
from namp.feedback import fork
from namp.puct import PUCT

ARCHIVE = PRIOR.parent / "portability159"
TEST = range(159101, 159105)
LEVEL = CFG.max_scales - 1


def seeds(t, c):
    # 不同任务、状态的扰动独立，同一状态的十个候选共用两条新扰动。
    base = 1590000 + 1000 * TASK_ORDER.index(t) + 10 * (c - (158000 if c in CASES else 159000))
    if c in TEST:
        base += 10000
    return [base + 1, base + 2]


def plan_at(branch, index):
    choose, rank = search.choose_direction, PUCT.rank
    calls, seen = [], {}

    def record(node, prior, budget, exploration=0.0):
        scores, ranked = rank(node, prior, budget, exploration)
        assert not exploration
        calls.append(
            dict(
                prior=prior.tolist(),
                scores=scores.tolist(),
                visits=node.visits.tolist(),
                shortlist=ranked.tolist(),
            )
        )
        return scores, ranked

    def intervene(planner, graph, chain):
        if len(calls) != LEVEL:
            return choose(planner, graph, chain)
        assert not graph.exp.any()
        features = inspect_chain(planner, graph, chain)
        credit = choose(planner, graph, chain)
        choices = search.candidates(planner, graph.exp)
        assert len(choices) == 10
        seen.update(
            features=features,
            choices=choices.tolist(),
            heads=credit.heads.tolist(),
            policy=credit.direction.tolist(),
            matrix=credit.matrix.toarray().tolist(),
            **calls[-1],
        )
        return replace(credit, reference=(index, choices[index]))

    with (
        patch.object(PUCT, "rank", record),
        patch.object(search, "choose_direction", intervene),
    ):
        d = branch.plan(alternative_level=LEVEL)
    assert len(d.passes[0]["path"]) == LEVEL and len(calls) == len(d.credits)
    assert d.credits[LEVEL].direction.tolist() == seen["choices"][index]
    return seen


def trial(t, c):
    g = "a" if c % 2 else "b"
    planner, sha = restore(t, g, c, "learner")
    env = planner.boundary.env
    prefix = []
    if c in CASES:
        env.steps = START[t] if c < 158105 else env.limit - 8
        env.s[2] = env.steps
    else:
        # 自然前缀不读未来冲击，不回退到最后一个安全步，也不替换失败案例。
        for _ in range(START[t]):
            d = planner.plan()
            prefix.append(d.action)
            if planner.execute(d):
                break
    row = dict(
        task=t,
        case=c,
        stream=g,
        source=sha,
        prefix=prefix,
        state=env.s.tolist(),
        step=env.steps,
        trials=[],
    )
    if env.event(env.s):
        return row
    for j in range(10):
        branch = fork(planner)
        observed = plan_at(branch, j)
        if j == 0:
            row.update(observed)
        assert all(row[k] == v for k, v in observed.items())
        row["trials"].append([path(branch, seed) for seed in seeds(t, c)])
    assert not planner.C.updates
    return row


def job(spec):
    folder, t, c = spec
    data = trial(t, c)
    if c in CASES:
        original = next(
            r for r in read(PRIOR / "trials.json.gz") if r["case"] == c and r["task"] == t
        )
        assert all(data[k] == v for k, v in original.items() if k != "paths")
        for paths, old in zip(data["trials"], original["paths"], strict=True):
            assert all(list(p["actions"][0]) == old["actions"][0] for p in paths)
    _save(folder / f"{t}_{c}.json.gz", data)
    print(t, c, sum(len(p["rewards"]) for d in data["trials"] for p in d), flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(folder, t, c) for c in (*CASES, *TEST) for t in TASK_ORDER]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    run(args.folder, args.workers)

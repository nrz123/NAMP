"""独立选向测试。固定 R156 末态，观察第二轮开始时的完整细链及各方向的后续轨迹。"""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.diverse import _save, read
from experiments.input_features import PREVIOUS, inspect_chain, observe
from experiments.input_grid import TASK_ORDER, prepare
from experiments.input_peak import FRAME, REMAINING
from experiments.input_replay import PRIOR
from experiments.ranking import CFG, TASKS
from namp import search
from namp.feedback import fork
from namp.planner import Planner
from namp.puct import PUCT
from namp.training import _digest, _identity, _restore, _snapshot
from namp.trajectory import simulate, stage

CASES = range(158101, 158109)
START = dict(buffer=8, thermal=12, drift=10, cascade=9, servo=9, pendulum=9)


def restore(t, g, case, version):
    p = Planner(TASKS[t][0](case), CFG)
    state = read(PRIOR / g / t / f"{version}.json.gz")
    n = _restore(p, state, _identity(p))
    sha = _digest(state)
    assert _digest(_snapshot(p, _identity(p), n)) == sha
    p.branch += 1
    return p, sha


def run_case(t, case):
    g = "ab"[(case - CASES.start) % 2]
    p, sha = restore(t, g, case, "learner")
    env = p.boundary.env
    # 使用新初态和该种子的独立噪声。前四例设在阶段变化前，另四例剩八步。
    env.steps = START[t] if case < 158105 else env.limit - 8
    env.s[2] = env.steps
    level = CFG.max_scales - 1
    choose, rank = search.choose_direction, PUCT.rank
    base = {}
    paths = []
    for index in range(10):
        branch = fork(p)
        calls = []
        observation = {}

        def record(node, prior, budget, exploration=0.0):
            scores, ranked = rank(node, prior, budget, exploration)
            assert exploration == 0
            calls.append(
                dict(prior=prior.tolist(), scores=scores.tolist(), shortlist=ranked.tolist())
            )
            return scores, ranked

        def intervene(planner, graph, chain):
            if len(calls) != level:
                return choose(planner, graph, chain)
            assert not graph.exp.any()
            x = inspect_chain(planner, graph, chain)
            credit = choose(planner, graph, chain)
            choices = search.candidates(planner, graph.exp)
            assert len(choices) == 10
            observation.update(
                features=x,
                choices=choices.tolist(),
                matrix=credit.matrix.toarray().tolist(),
                heads=credit.heads.tolist(),
                policy=credit.direction.tolist(),
                **calls[-1],
            )
            return replace(credit, reference=(index, choices[index]))

        with (
            patch.object(PUCT, "rank", record),
            patch.object(search, "choose_direction", intervene),
        ):
            d = branch.plan(alternative_level=level)
        assert len(d.passes[0]["path"]) == level and len(d.credits) == len(calls)
        assert d.credits[level].direction.tolist() == observation["choices"][index]
        if index == 0:
            base = observation
        assert base == observation
        branch.execute(d)
        reward = stage(branch.boundary.env)
        tail = simulate(branch, None, None)
        paths.append(
            dict(actions=[d.action, *tail["actions"]], rewards=[reward, *tail["rewards"]])
        )
        assert not branch.C.updates
    return dict(
        task=t,
        stream=g,
        case=case,
        step=env.steps,
        state=env.s.tolist(),
        source=sha,
        paths=paths,
        **base,
    )


def previous(row, kind):
    """核对独立方向对和同格反例在选向之前的现场。"""
    t = row["task"]
    if kind == "pair":
        p, sha = restore(t, row["origin"], row["case"], "start")
        level = row["level"]
    else:
        p, sha = prepare(
            t,
            row.get("stream", "a"),
            row.get("case", FRAME),
            row.get("remaining", REMAINING.get(t)),
            row["side"],
        )
        level = 0
    assert sha == row["source"]
    output = []
    with observe({p.boundary.env.steps: level}, output):
        d = p.plan()
    credit = d.credits[level]
    assert credit.matrix.toarray().tolist() == row["matrix"]
    assert credit.heads.tolist() == row["heads"]
    if kind == "pair":
        assert credit.target.tolist() == row["target"]
        assert credit.alternative().target.tolist() == row["other"]
    else:
        assert credit.direction.tolist() == row["policy"]
    return output[0]


def job(spec):
    folder, t, case = spec
    data = run_case(t, case)
    _save(folder / f"{t}_{case}.json.gz", data)
    print(t, case, sum(len(x["rewards"]) for x in data["paths"]), flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(folder, t, c) for c in CASES for t in TASK_ORDER]
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


def replay(folder):
    for name in ("pair", "exact", "peak"):
        if name == "pair":
            rows = read(PRIOR / "preference.json.gz")
        else:
            rows = read(PREVIOUS / f"{name}.json.gz")
            if name == "peak":
                rows = [r for r in rows if r["index"] == 0]
        _save(folder / f"{name}.json.gz", [previous(r, name) for r in rows])
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay(args.folder)
    else:
        run(args.folder, args.workers)

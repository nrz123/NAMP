"""R155 四项随机仿真。两条训练流分别比较同一起点和末态，全部沿用 R154 学习器。"""

import argparse
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diverse import _save, migrate, read
from experiments.risk import ARCHIVE as PREVIOUS
from experiments.risk import CFG as PRIOR
from experiments.risk import TASKS as OLD
from namp import CrossConfig, run_episode, uncertainty
from namp.planner import Planner
from namp.training import _summary, training_session
from scenarios.shocks import Buffer, Cascade, Pendulum, Servo

ARCHIVE = PREVIOUS.parent / "portability155"
TASKS = {
    "buffer": (Buffer, "production"),
    "cascade": (Cascade, "flood"),
    "servo": (Servo, "following"),
    "pendulum": (Pendulum, "wheel"),
}
STREAMS = {"a": range(155001, 155017), "b": range(155021, 155037)}
TEST = range(155101, 155109)
BASE = replace(PRIOR, guard_horizon=0, verify_unknown=False)
CFG = CrossConfig(**asdict(BASE))
PHASES = {"before": "start", "after": "learner"}


def donor(t, group):
    return PREVIOUS / group / TASKS[t][1] / "learner.json.gz"


def transfer(t, group):
    make, src = TASKS[t]
    return migrate(donor(t, group), OLD[src][0](154001), make(155001))


def train(folder, t, g):
    root = folder / g / t
    logs = []
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "learner.json.gz"
        for c in STREAMS[g]:
            r = run_episode(TASKS[t][0](c), target, CFG, source=root / "start.json.gz")
            assert r["training"]["loaded"]
            logs.append(r)
            print(
                "train",
                t,
                g,
                c,
                r["steps"],
                r["metrics"]["pairs"] - r["metrics"].get("ties", 0),
                flush=True,
            )
        _save(root / "train.json.gz", logs)
        _save(root / "learner.json.gz", read(target))


def decision(p, cfg):
    # 回传末层观察器持有图的引用。plan 返回时已完成 commit，读到执行前的最终值。
    def observe(levels, graph, stage):
        if graph is levels[0] and stage == "0":
            observe.graph = graph

    p.observe_backup = observe
    d = p.plan()
    graph = observe.graph
    n = len(p.actions)
    fit = graph.scores(graph.root)[:n]
    q = uncertainty.estimates(graph, graph.root, cfg, p.layer_decay)[:n]
    paths = [s["path"] for s in d.passes]
    assert all(s["search"] and s["priors"] == len(s["path"]) for s in d.passes)
    assert len(d.credits) == sum(map(len, paths))
    risk = d.verification["risk"]
    assert d.verification["calls"] == 0 and "horizon" not in risk
    return d, dict(
        paths=paths,
        fit=fit.tolist(),
        q=q.tolist(),
        v=graph.read(graph.root),
        missing=d.passes[-1]["missing"][:n],
        std=risk["std"][:n],
        score=[float(v) for _, v in d.candidates[:n]],
        action=d.action,
    )


def frozen(t, c, g, phase, source):
    env = TASKS[t][0](c)
    p = Planner(env, CFG)
    path = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and info["before"] == _summary(read(source))
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % CFG.window == 0:
                p.branch += 1
            d, row = decision(p, CFG)
            p.execute(d)
            path.append(dict(row, state=env.s.tolist()))
        assert (
            not p.C.updates
            and sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
        )
    return dict(
        task=t,
        phase=phase,
        stream=g,
        case=c,
        source=info["before"]["state_sha256"],
        path=path,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, t, g, phase, c = spec
    if phase == "train":
        return train(folder, t, g)
    root = folder / g / t
    r = frozen(t, c, g, phase, root / f"{PHASES[phase]}.json.gz")
    _save(root / f"{phase}_{c}.json.gz", r)
    print(phase, t, g, c, len(r["path"]), flush=True)


def run(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    _save(folder / "config.json.gz", asdict(CFG))
    groups = [(t, g) for t in TASKS for g in STREAMS]
    for t, g in groups:
        root = folder / g / t
        root.mkdir(parents=True)
        _save(root / "start.json.gz", transfer(t, g))
    with get_context("spawn").Pool(workers) as pool:

        def jobs(phase):
            return [(folder, t, g, phase, c) for c in TEST for t, g in groups]

        list(
            pool.imap_unordered(
                job, [(folder, t, g, "train", None) for t, g in groups] + jobs("before")
            )
        )
        list(pool.imap_unordered(job, jobs("after")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.folder, args.workers)

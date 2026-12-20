"""六项随机仿真。R155 同流存档继续训练，隔离冻结对照以及全程方向探针。"""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diverse import _save, migrate, read
from experiments.learning import ARCHIVE as PREVIOUS
from experiments.learning import CFG as PRIOR
from experiments.learning import PHASES, decision
from experiments.learning import TASKS as OLD
from namp import RankingConfig, run_episode
from namp.planner import Planner
from namp.training import training_session
from scenarios.shocks import Drift, Thermal

ARCHIVE = PREVIOUS.parent / "portability156"
TASKS = {
    "thermal": (Thermal, "cascade"),
    "drift": (Drift, "servo"),
    **{t: (make, t) for t, (make, _) in OLD.items()},
}
STREAMS = {"a": range(156001, 156017), "b": range(156021, 156037)}
TEST = range(156101, 156109)
PREFERENCE = range(156201, 156213)
CFG = RankingConfig(**asdict(PRIOR))


def transfer(t, g):
    make, src = TASKS[t]
    source = PREVIOUS / g / src / "learner.json.gz"
    return migrate(source, OLD[src][0](155001), make(156001)) if src != t else read(source)


def train(folder, t, g):
    root = folder / g / t
    logs = []
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "learner.json.gz"
        for c in STREAMS[g]:
            r = run_episode(TASKS[t][0](c), target, CFG, source=root / "start.json.gz")
            assert r["training"]["loaded"]
            logs.append(r)
            print("train", t, g, c, r["steps"], len(r["windows"][0]["updates"]), flush=True)
        _save(root / "train.json.gz", logs)
        _save(root / "learner.json.gz", read(target))


def frozen(t, c, g, phase, source):
    env = TASKS[t][0](c)
    p = Planner(env, CFG)
    path = []
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "eval.gz", source=source) as (info, _),
    ):
        p.branch += 1
        while env.steps < env.limit and not env.event(env.s):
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
    jobs = [(folder, t, g, "train", None) for t, g in groups]
    jobs.extend((folder, t, g, "before", c) for c in TEST for t, g in groups)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))
        list(
            pool.imap_unordered(
                job, [(folder, t, g, "after", c) for c in TEST for t, g in groups]
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.folder, args.workers)

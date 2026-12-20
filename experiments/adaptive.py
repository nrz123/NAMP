"""R153 在 R152 同任务、同训练流存档上比较逐轮搜索和固定路径。"""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.calibrated import ARCHIVE as PREVIOUS
from experiments.calibrated import TASKS
from experiments.diverse import CFG as FIXED
from experiments.diverse import _save, read
from namp import Config, run_episode
from namp.planner import Planner
from namp.training import _summary, training_session

ARCHIVE = PREVIOUS.parent / "portability153"
CFG = Config(**asdict(FIXED))
TEST = range(153101, 153113)
STREAMS = {"a": range(153001, 153005), "b": range(153021, 153025)}
REPLAY = {"heat": (152112,), "following": (152110, 152113)}
METHODS = {
    "fixed": ("a", "start", FIXED),
    "before": ("a", "start", CFG),
    "a": ("a", "learner", CFG),
    "b": ("b", "learner", CFG),
}


def donor(task, group):
    return PREVIOUS / group / task / "learner.json.gz"


def cases(task):
    return (*TEST, *REPLAY.get(task, ()))


def train(root, t, g):
    logs = []
    with TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "learner.json.gz"
        for c in STREAMS[g]:
            r = run_episode(TASKS[t][0](c), target, CFG, source=root / "start.json.gz")
            assert r["training"]["loaded"]
            logs.append(r)
            print(g, t, c, r["steps"], flush=True)
        _save(root / "train.json.gz", logs)
        _save(root / "learner.json.gz", read(target))


def frozen(t, c, phase, source):
    env = TASKS[t][0](c)
    cfg = METHODS[phase][2]
    p = Planner(env, cfg)
    path = []

    # 固定动作顺序记录末轮原始分，供离线审计。可达性标签不进入执行。
    def observe(levels, graph, stage):
        if graph is levels[0] and stage == "0":
            observe.graph = graph

    p.observe_backup = observe
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=source) as (info, _),
    ):
        assert info["loaded"] and info["before"] == _summary(read(source))
        while env.steps < env.limit and not env.event(env.s):
            if env.steps % cfg.window == 0:
                p.branch += 1
            d = p.plan()
            paths = [s["path"] for s in d.passes]
            for i, s in enumerate(d.passes):
                assert s["search"] == (cfg.dynamic_scales or i == 0)
                assert s["priors"] == (len(s["path"]) if s["search"] else 0)
            assert len(d.credits) == sum(s["priors"] for s in d.passes)
            raw = observe.graph.scores(observe.graph.root)[
                : len(p.actions)
            ] - p.layer_decay * np.asarray(d.passes[-1]["missing"][: len(p.actions)])
            p.execute(d)
            path.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    paths=paths,
                    raw=raw.tolist(),
                    score=[q for _, q in d.candidates[: len(p.actions)]],
                )
            )
        assert not p.C.updates
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
    return dict(
        task=t,
        phase=phase,
        case=c,
        source=info["before"]["state_sha256"],
        path=path,
        calls=env.calls - env.steps,
        metrics=dict(p.metrics),
    )


def job(spec):
    folder, t, phase, c = spec
    if phase == "train":
        return train(folder / c / t, t, c)
    g, name, _ = METHODS[phase]
    root = folder / g / t
    r = frozen(t, c, phase, root / f"{name}.json.gz")
    _save(root / f"{phase}_{c}.json.gz", r)
    print(phase, t, c, len(r["path"]), flush=True)


def run(folder, workers, part):
    if part in ("all", "fixed"):
        for t in TASKS:
            for g in STREAMS:
                path = folder / g / t
                path.mkdir(parents=True, exist_ok=False)
                _save(path / "start.json.gz", read(donor(t, g)))
    with get_context("spawn").Pool(workers, maxtasksperchild=36) as pool:

        def evaluate(phase):
            return [(folder, t, phase, c) for t in TASKS for c in cases(t)]

        if part in ("all", "fixed"):
            list(pool.imap_unordered(job, evaluate("fixed")))
        if part in ("all", "dynamic"):
            training = [(folder, t, "train", g) for t in TASKS for g in STREAMS]
            list(pool.imap_unordered(job, training + evaluate("before")))
            list(pool.imap_unordered(job, evaluate("a") + evaluate("b")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", choices=("all", "fixed", "dynamic"), default="all")
    args = parser.parse_args()
    run(args.folder, args.workers, args.part)

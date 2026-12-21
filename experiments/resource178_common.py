"""用未干预的 A12 历史生成同状态分支，并保留完全相同的模型、搜索树及历史。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.resource178 import ARMS, NEW, STEP, allocation, base, observe, planner
from namp.feedback import fork
from namp.training import _digest, _save


def probe(g, c):
    env = base.Meter(c)
    env.limit_calls = base.CAP
    p = planner.Planner(env, base.CFG)
    p.memory = base.TailMemory()
    prefix = []
    options = {}
    with (
        TemporaryDirectory() as tmp,
        base.training_session(p, Path(tmp) / "r.gz", source=base.checkpoint(g)) as (info, _),
        base.treatment("C"),
    ):
        assert info["loaded"] and env.calls == 45
        old = _digest(p.C.checkpoint_weights())
        p.branch += 1
        while env.steps < STEP - 1 and not env.event(env.s):
            start = env.calls - env.steps if env.steps else 0
            env.limit_calls = start + base.CAP
            with p.memory.track():
                d = p.plan()
            cost = env.calls - env.steps - start
            p.execute(d)
            prefix.append(
                dict(
                    action=d.action,
                    state=env.s.tolist(),
                    reward=base.stage(env),
                    paths=[x["path"] for x in d.passes],
                    cost=cost,
                )
            )
        if not env.event(env.s):
            p.memory.graph = p.memory.sim = None
            for arm in ARMS:
                b = fork(p)
                assert b.c == base.CFG
                b.c = base.CFG
                e = b.boundary.env
                start = e.calls - e.steps
                e.limit_calls = start + base.CAP
                with allocation(arm), b.memory.track():
                    d, r = observe(b, planner.Planner.plan, True)
                cost = e.calls - e.steps - start
                assert cost <= base.CAP and p.c is base.CFG
                r.pop("cpu")
                r.pop("wall")
                options[arm] = dict(
                    base=cost, action=d.action, paths=[x["path"] for x in d.passes], **r
                )
        assert not p.C.updates and not p.explore and old == _digest(p.C.checkpoint_weights())
        assert sum(float(n.visits.sum()) for n in p.tree.values()) == info["before"]["visits"]
        f = p.boundary.frame
        return dict(
            case=c,
            stream=g,
            source=info["before"]["state_sha256"],
            prefix=prefix,
            options=options,
            h=list(f.h),
            origin=list(f.origin),
        )


def job(spec):
    folder, g, c = spec
    path = folder / f"{g}_{c}.json.gz"
    if path.exists():
        return
    z = probe(g, c)
    _save(path, z)
    print(g, c, len(z["options"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, [(args.folder, g, c) for c in NEW for g in "ab"]))

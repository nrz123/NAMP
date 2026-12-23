"""Common R216 fixed checkpoints for a paired, strict-budget grid sweep."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import process_time

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight216 import study as parent
from experiments.flight216_run import Audit
from experiments.flight217 import ARMS, SOURCE, TEST, make
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _digest, _identity, _save
from scenarios.flight203 import TASKS

BANKS = {}


def run(seed, task, arm, group):
    base, info = BANKS[group]
    p = make(seed, task, arm, Audit)
    p.trace_rows = []
    p.audit_channels = True
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    env = _digest([e.s, e.wind, e.goal, p.boundary.frame.origin, p.boundary.frame.h])
    log = []
    stop = None
    while e.steps < e.limit and not e.event(e.s):
        t = process_time()
        try:
            d, r = measure(p, "post")
        except RuntimeError as err:
            reason = err.args[0]
            if not isinstance(reason, tuple) or reason[:3] != (seed, e.steps, "post"):
                raise
            assert reason[3] in ("cpu", "calls")
            stop = dict(
                reason=reason[3],
                step=e.steps + 1,
                calls=e.calls - e.steps - e.start_calls,
                elapsed=process_time() - t + (0 if e.steps else p.start_cost),
            )
            break
        assert 0 < r["cpu"] <= LIMIT and 0 < r["calls"] <= CAP
        policy = p.trace_rows[-1]
        assert len(policy) == len(r["contacts"])
        p.execute(d)
        log.append(
            dict(
                cpu=r["cpu"],
                calls=r["calls"],
                contacts=r["contacts"],
                policy=policy,
                action=d.action,
                state=e.s.copy(),
            )
        )
    assert sum(s["calls"] for s in log) + (stop or {}).get("calls", 0) == e.calls - e.steps
    return dict(
        seed=seed,
        task=task,
        arm=arm,
        checkpoint=info["state_sha256"],
        env=env,
        event=e.event(e.s),
        log=log,
        stop=stop,
        hits=p.metrics["restored_puct_context_hits"],
    )


def trial(job):
    root, seed, task, arm = job
    group = stream(seed)
    dest = root / "trials" / arm / f"{seed}_{task}.json.gz"
    if dest.exists():
        assert read(dest)["checkpoint"] == BANKS[group][1]["state_sha256"]
        return
    gc.collect()
    data = run(seed, task, arm, group)
    _save(dest, data)
    print(
        seed,
        task,
        arm,
        len(data["log"]),
        (data["stop"] or {}).get("reason", data["event"]),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--count", type=int, default=len(TEST), choices=range(1, len(TEST) + 1))
    ap.add_argument("--groups", nargs="+", choices=("a", "b"), default=("a", "b"))
    args = ap.parse_args()
    gc.disable()
    preload()
    for group in args.groups:
        BANKS[group] = parent.load(SOURCE / group, "fixed")
        gc.collect()
        print("loaded", group, flush=True)
    gc.freeze()
    for arm in ARMS:
        (args.folder / "trials" / arm).mkdir(exist_ok=True, parents=True)
    jobs = []
    for c in TEST[: args.count]:
        if stream(c) not in BANKS:
            continue
        for i, task in enumerate(TASKS):
            k = (c // 2 + i) % len(ARMS)
            jobs.extend((args.folder, c, task, arm) for arm in ARMS[k:] + ARMS[:k])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        list(pool.map(trial, jobs))


if __name__ == "__main__":
    main()

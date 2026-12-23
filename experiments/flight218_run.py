"""Frozen R218 runs and paired first-command interventions, no budget retries."""

import argparse
import gc
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import process_time

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight216_run import Audit, mode
from experiments.flight217 import study as parent
from experiments.flight218 import ARMS, SOURCE, TEST, make, study
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.graph import PRUNED
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

BANKS = {}
PROBES = TEST[:8]


class Trace(Audit):
    def _build_levels(self, previous, credits, alternative_level):
        levels, path, rescan = super()._build_levels(previous, credits, alternative_level)
        chains = {g: z for (g, _), z in self.chain_cache.items()}
        z = chains[levels[0]]
        self.trace_rows[-1][-1].update(
            widths=[len(layer) for layer in z["layers"]],
            pruned=z["events"].get(PRUNED, 0.0),
            coarse_pruned=sum(chains[g]["events"].get(PRUNED, 0.0) for g in levels[1:]),
        )
        return levels, path, rescan


def load_group(root, group):
    # All trained branches usually append to the R217 tree. Share a read-only
    # prefix only after comparing its exact serialized bytes. If an old node was
    # updated, use the standard full restore for that arm instead.
    folder = SOURCE / group
    base, start = parent.load(folder, "20")
    before = gzip.decompress((folder / "learned.json.gz").read_bytes())
    marker = b'"tree":['
    prefix = before[before.index(marker) + len(marker) : before.index(b'],"updates":')]
    for arm in ARMS:
        child = root / arm / group
        meta = read(child / "training.json.gz")
        assert all(meta[k] == v for k, v in study.metadata(arm, group, start).items())
        info = meta["end"]
        raw = gzip.decompress((child / "learned.json.gz").read_bytes())
        assert sha256(raw).hexdigest() == info["state_sha256"]
        i = raw.index(marker) + len(marker)
        if not raw.startswith(prefix, i):
            BANKS[group, arm] = study.load(child, arm)
            continue
        tail = raw[i + len(prefix) :]
        assert tail.startswith((b",", b"]"))
        state = json.loads(raw[:i] + tail.removeprefix(b","))
        assert all(len(row) == 6 and row[5] for row in state["tree"])
        p = make(TEST.start, "near", arm, Trace)
        _restore(p, state, _identity(p))
        p.tree = {**base.tree, **p.tree}
        p.legacy = base.legacy
        assert len(p.tree) == info["contexts"]
        BANKS[group, arm] = p, info
    print("loaded", group, flush=True)


def run(seed, task, arm, first=None, reference=None):
    base, info = BANKS[stream(seed), arm]
    p = make(seed, task, arm, Trace)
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
        if first is not None and not e.steps:
            assert list(d.action) == reference["action"] and r["calls"] == reference["calls"]
            assert first in p.root_predictions
            assert [v["weights"] for v in policy] == [v["weights"] for v in reference["policy"]]
            p._decision_ticket = d = replace(d, action=first)
        p.execute(d)
        row = dict(cpu=r["cpu"], calls=r["calls"], action=d.action, state=e.s.copy())
        if first is None:
            row.update(contacts=r["contacts"], policy=policy)
        log.append(row)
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
    root, seed, task, arm, probe = job
    dest = root / ("probes" if probe else "trials") / arm / f"{seed}_{task}.json.gz"
    fingerprint = BANKS[stream(seed), arm][1]["state_sha256"]
    if dest.exists():
        assert read(dest)["checkpoint"] == fingerprint
        return
    gc.collect()
    if probe:
        original = read(root / "trials" / arm / dest.name)
        assert original["checkpoint"] == fingerprint
        results = {}
        if original["log"]:
            s = original["log"][0]
            known = {tuple(s["action"]): "main"}
            for k in (0, 2):
                action = mode(s["policy"][k])
                if action is None:
                    continue
                if action in known:
                    results[str(k)] = known[action]
                else:
                    results[str(k)] = run(seed, task, arm, action, s)
                    known[action] = str(k)
        data = dict(seed=seed, task=task, arm=arm, checkpoint=fingerprint, results=results)
    else:
        data = run(seed, task, arm)
    _save(dest, data)
    print("probe" if probe else "trial", seed, task, arm, data.get("event"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--groups", nargs="+", choices=("a", "b"), default=("a", "b"))
    args = ap.parse_args()
    gc.disable()
    preload()
    for group in args.groups:
        load_group(args.folder, group)
        gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        for probe, seeds in [(False, TEST), (True, PROBES)]:
            for arm in ARMS:
                (args.folder / ("probes" if probe else "trials") / arm).mkdir(
                    exist_ok=True, parents=True
                )
            jobs = []
            for c in seeds:
                if stream(c) not in args.groups:
                    continue
                for i, t in enumerate(TASKS):
                    k = (c // 2 + i) % len(ARMS)
                    jobs.extend((args.folder, c, t, a, probe) for a in ARMS[k:] + ARMS[:k])
            list(pool.map(trial, jobs))


if __name__ == "__main__":
    main()

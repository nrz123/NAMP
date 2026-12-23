"""R221. Frozen closed-loop evaluation from independent post-training snapshots."""

import argparse
import gc
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

from experiments import flight220, flight221
from experiments.flight207_shadow import PrivateNodes
from experiments.flight216_run import Audit
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.graph import GOAL
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

ARMS = flight221.ARMS
BANKS = {}


study = flight221.study


class Trace(Audit):
    def _build_levels(self, previous, credits, alternative_level):
        graphs, path, rescan = super()._build_levels(previous, credits, alternative_level)
        chains = {g: z for (g, _), z in self.chain_cache.items()}
        item = self.trace_rows[-1][-1]
        contacts = []
        for g in graphs:
            z = chains[g]
            pos = z["events"].get(GOAL, 0.0)
            root = g.regions.anchor(g.points[g.root]) == 1 if pos > 0 else False
            contacts.append([pos, bool(root), len(z["paths"]), g.n])
        item.update(contacts=contacts, widths=[len(x) for x in chains[graphs[0]]["layers"]])
        return graphs, path, rescan


def load(root, group, stage="training", wait=False, *, study=study):
    # Share only unchanged old PUCT entries. Restore altered or new entries
    # separately. Older actions without a context require a full restore.
    folder = root / "start" / group
    base, start = study.previous_load(folder, study.source_arm)
    raw = gzip.decompress((folder / "learned.json.gz").read_bytes())
    marker = b'"tree":['
    old = raw[raw.index(marker) + len(marker) : raw.index(b'],"updates":')]
    del raw
    original = None
    for arm in study.arms:
        child = root / stage / arm / group
        if wait:
            import time

            while not (child / "training.json.gz").exists():
                time.sleep(2)
        if stage != "training":
            previous = {"extended": "training", "followup": "extended", "fresh": "followup"}[
                stage
            ]
            start = read(root / previous / arm / group / "training.json.gz")["end"]
        meta = read(child / "training.json.gz")
        assert all(meta[k] == v for k, v in study.metadata(arm, group, start).items())
        info = meta["end"]
        raw = gzip.decompress((child / "learned.json.gz").read_bytes())
        assert sha256(raw).hexdigest() == info["state_sha256"]
        i = raw.index(marker) + len(marker)
        if raw.startswith(old, i):
            tail = raw[i + len(old) :]
            assert tail.startswith((b",", b"]"))
            state = json.loads(raw[:i] + tail.removeprefix(b","))
        else:
            if original is None:
                original = json.loads(b"[" + old + b"]")
            state = json.loads(raw)
            tree = state["tree"]
            assert len(tree) >= len(original)
            changed = [r for r, ref in zip(tree, original) if r != ref]
            state["tree"] = changed + tree[len(original) :]
            if any(len(row) != 6 or not row[5] for row in changed):
                BANKS[group, arm] = study.load(child, arm)
                continue
            del tree
        assert all(len(row) == 6 and row[5] for row in state["tree"])
        p = study.make(study.test.start, "near", arm, Trace)
        _restore(p, state, _identity(p))
        p.tree = {**base.tree, **p.tree}
        p.legacy = base.legacy
        assert len(p.tree) == info["contexts"]
        BANKS[group, arm] = p, info
    print("ready", group, flush=True)


def run(job, *, make=study.make, trace=Trace):
    root, seed, task, arm = job
    base, info = BANKS[stream(seed), arm]
    dest = root / "trials" / arm / f"{seed}_{task}.json.gz"
    if dest.exists():
        d = read(dest)
        assert d["checkpoint"] == info["state_sha256"] and (d["seed"], d["task"], d["arm"]) == (
            seed,
            task,
            arm,
        )
        return
    gc.collect()
    p = make(seed, task, arm, trace)
    assert _identity(p) == _identity(base) and not p.explore and p.c == flight220.config("off")
    p.trace_rows = []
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
        e.begin()
        cold = p.start_cost if not e.steps else 0.0
        before = p.metrics.copy()
        _, d, _, reason, cpu, _ = decide(e, p, None, None, LIMIT - cold)
        cpu += cold
        n = e.calls - e.steps - e.start_calls
        assert 0 <= n <= CAP
        delta = p.metrics - before
        metrics = {
            k: delta[k]
            for k in (
                "translated_predictions",
                "velocity_hits",
                "velocity_rechecks",
                "span_stops",
                "oracle_samples",
                "geometry_groups",
                "geometry_sources",
                "geometry_actions",
                "removed_self_loops",
                "partial_self_loops",
                "geometry_leaves",
                "off_chain_leaves",
                "recursive_extra",
                "prior_calls",
                *getattr(trace, "extra_metrics", ()),
            )
        }
        # A nonpositive timer reading is invalid. Keep the attempt as an
        # interruption, with its raw measurement, without executing a control.
        if not reason and (cpu <= 0 or n == 0):
            reason = "invalid_meter"
        if not reason and cpu > LIMIT:
            reason = "cpu"
        if reason:
            assert reason in ("calls", "cpu", "invalid_meter")
            stop = dict(
                reason=reason,
                calls=n,
                cpu=max(0, cpu),
                raw_cpu=cpu,
                step=e.steps + 1,
                metrics=metrics,
            )
            break
        assert 0 < cpu <= LIMIT and 0 < n <= CAP
        policy = p.trace_rows[-1]
        assert len(policy) == len(d.passes)
        for t in d.passes:
            counts = t["nodes"]
            assert 0 < counts[0] <= p.c.budget_cap
            assert max(counts) <= p.c.budget_cap
        p.execute(d)
        log.append(
            dict(
                cpu=cpu,
                calls=n,
                action=d.action,
                state=e.s.copy(),
                policy=policy,
                paths=[r["path"] for r in d.passes],
                values=[r["after"] for r in d.passes],
                metrics=metrics,
            )
        )
    assert sum(t["calls"] for t in log) + (stop or {}).get("calls", 0) == e.calls - e.steps
    assert not p.C.updates
    out = dict(
        arm=arm,
        seed=seed,
        task=task,
        env=env,
        checkpoint=info["state_sha256"],
        hits=p.metrics["restored_puct_context_hits"],
        event=int(e.event(e.s)),
        log=log,
        stop=stop,
    )
    _save(dest, out)
    print(seed, task, arm, e.steps, out["event"], (stop or {}).get("reason"), flush=True)


def main(study=study, trace=Trace, stage="extended"):
    arms = study.arms
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--wait", action="store_true", help="wait for each training snapshot")
    args = ap.parse_args()
    gc.disable()
    preload()
    for group in ("a", "b"):
        load(args.root, group, stage, args.wait, study=study)
        gc.collect()
    gc.freeze()
    for arm in study.arms:
        (args.root / "trials" / arm).mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in study.test:
        for i, task in enumerate(TASKS):
            k = (seed + i) % len(arms)
            jobs.extend((args.root, seed, task, a) for a in arms[k:] + arms[:k])
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        list(pool.map(partial(run, make=study.make, trace=trace), jobs, chunksize=1))


if __name__ == "__main__":
    main()

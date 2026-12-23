"""Trace stopped penalties at the first R215 decision, outside the primary experiment."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table
from experiments.flight209 import GROUPS
from experiments.flight215 import ROOT, SOURCE, TEST, make, study
from experiments.flight215_run import Audit, enters_stopped
from experiments.flight_evaluation import evaluate_flight
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.graph import event_of
from namp.signed import Signed
from namp.training import _digest
from scenarios.flight203 import TASKS

EPS = 1e-10
ZERO = (0.0, 0.0)


class Origins(Signed):
    """Split the negative channel into boundary reads, stopped writes and other failures."""

    def __init__(self):
        super().__init__("scalar")
        self.sources = {}

    def visible(self, v, k, old):
        if old is None or old.revision == 0:
            return ZERO
        total = self.records[old.revision][1]
        if total == 0:
            return ZERO
        # The same overlap discount applies to every source of negative value.
        scale = self.read(v, k, old)[1] / total
        x, y = self.sources[old.revision]
        return x * scale, y * scale

    def trace(self, g, i, row):
        edge = stored = 0.0
        v = g.regions
        for label, w in row.coefficient.items():
            if event_of(label) is not None or not w:
                continue
            kind, dst = g.resolve(i, label)
            k = g.points[dst] if kind == "known" else dst
            if kind == "known" and g.dead(dst) and v.anchor(k) is None:
                edge += w
            else:
                x, y = self.visible(v, k, v.lookup(k))
                edge += w * x
                stored += w * y
        return edge, stored

    def update(self, g, i, row, incoming, var, p):
        v, k = g.regions, g.points[i]
        if v.anchor(k) is not None:
            return
        assert g.stopped_value == -1.0 and self.mode == "scalar"
        if g.dead(i):
            tag = (0.0, 1.0)
        else:
            old = v.lookup(k)
            prev = self.visible(v, k, old)
            current = self.trace(g, i, row)
            weight = 0 if old is None else p
            tag = tuple(
                weight * x + (1 - weight) * y for x, y in zip(prev, current, strict=True)
            )
        super().update(g, i, row, incoming, var, p)
        rev = v.field.revision
        assert sum(tag) <= self.records[rev][1] + EPS
        self.sources[rev] = tag


class Traced(Audit):
    def _choose_action(self, graph, step, passes, credits):
        decision = super()._choose_action(graph, step, passes, credits)
        rows = [self.row_cache[self.plan_root, a] for a in [*self.actions, decision.action]]
        self.tags = np.asarray([self.regions.signed.trace(graph, graph.root, r) for r in rows])
        assert (self.tags.sum(axis=1) <= np.asarray(self.root_parts)[:, 1] + EPS).all()
        self.direct = sum(enters_stopped(graph, r) for r in rows[:-1])
        return decision


def probe(job):
    seed, task, original = job
    gc.collect()
    p = make(seed, task, "negative", Traced)
    p.audit_channels = True
    p.stops = []
    p.regions.signed = Origins()
    try:
        result = evaluate_flight(
            p, seed, task, "negative", study, probe=True, geometry=True, actions=True
        )
    except RuntimeError as err:
        if isinstance(err.args[0], tuple) and err.args[0][-1] == "cpu":
            return None
        raise
    s = result["log"][0]
    assert original["env"] == result["env"] and original["checkpoint"] == result["checkpoint"]
    for key in ("action", "state", "calls", "post", "parts", "mask", "paths"):
        assert _digest(original["log"][0][key]) == _digest(s[key]), (seed, task, key)
    mask = np.array(s["mask"], bool)
    vals = p.tags[:-1][mask]
    effect = vals.sum(axis=1)
    return dict(
        seed=seed,
        task=task,
        eligible=int(mask.sum()),
        direct=p.direct,
        edge=float(max(vals[:, 0], default=0)),
        stored=float(max(vals[:, 1], default=0)),
        peak=float(max(effect, default=0)),
        spread=float(np.ptp(effect)) if len(effect) else 0.0,
        chosen=float(sum(p.tags[-1])),
        calls=s["calls"],
        cpu=s["cpu"],
    )


def run(root, workers):
    preload()
    folder = root / "frozen" / "records"
    gc.disable()
    rows = []
    for group in GROUPS:
        study.banks["negative"] = study.previous_load(SOURCE / group, "r214")
        gc.collect()
        gc.freeze()
        archived = read(folder / f"trials_{group}_negative.json.gz")
        jobs = [(d["seed"], d["task"], d) for d in archived]
        assert [(c, t) for c, t, _ in jobs] == [
            (c, t) for c in TEST if stream(c) == group for t in TASKS
        ]
        try:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("fork")
            ) as pool:
                results = list(pool.map(probe, jobs))
            for job, r in zip(jobs, results, strict=True):
                retried = r is None
                if retried:
                    r = probe(job)
                if r is None:
                    raise RuntimeError(("repeated CPU cutoff", job[:2]))
                rows.append(dict(**r, retried=int(retried)))
            print(group, "verified", len(jobs), flush=True)
        finally:
            gc.unfreeze()
            study.banks.clear()
            gc.collect()
    gc.enable()
    save_table(root / "sources.csv", rows)
    for k in ("direct", "edge", "stored", "peak", "spread", "chosen", "retried"):
        print(k, sum(r[k] > EPS for r in rows), len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    run(args.folder, args.workers)

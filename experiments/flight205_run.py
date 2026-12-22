"""R205. Evidence-limited coarse successor controls on the unchanged flight engine."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import flight199_run as audit
from experiments import flight204_run as prior
from experiments.flight197 import setup
from experiments.flight197_run import flags, measure
from experiments.flight199 import AnchorField, AnchorView
from experiments.flight200_pairs import shadow
from experiments.flight201_run import observed
from experiments.flight203 import Limited
from experiments.flight205 import ROOT, TEST, TRAIN, imported, training_tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import search
from namp.mapped import MappedView
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

PRE = ("pre_base", "pre_root", "pre_guard")
POST = ("fine", "base", "root", "guard", "root_mask", "guard_mask")
ARMS = PRE + POST


def eligible(hist):
    return bool(hist and hist[0] and not hist[-1])


class GuardView(AnchorView):
    def configure(self, mode, graph, data):
        assert mode == "empirical_guard" and data
        super().configure(mode, graph, data)
        self.root = graph.points[graph.root]
        self.opened = {}

    def anchor(self, point):
        point = tuple(point)
        if point in self.fixed:
            return self.fixed[point]
        v = MappedView.anchor(self, point)
        if v != -1 or max(self.width) == 1:
            return v
        if point == self.root:
            env = self.field.anchor_at.__self__
            if env.event(env.s):
                return v
        else:
            evidence = self.hist.get(point)
            if not eligible(evidence):
                return v
            self.opened[point] = evidence
        self.fixed[point] = None
        return None


class GuardField(AnchorField):
    view_type = GuardView


@lru_cache(maxsize=4)
def frozen(root, g, parent):
    if parent:
        state = imported(g)[0]
    else:
        log = read(root / g / "training.json.gz")
        assert [(x["seed"], x["task"]) for x in log["episodes"]] == training_tasks(g)
        state = read(root / g / "learned.json.gz")
        assert _digest(state) == log["episodes"][-1]["info"]["after"]["state_sha256"]
    p = setup(Limited(TEST.start, "near"))
    _restore(p, state, _identity(p))
    return p, _digest(state)


def planner(root, c, task, arm, *, parent=False):
    assert arm in ARMS
    base, digest = frozen(root, stream(c), parent or arm in PRE)
    p = setup(Limited(c, task), prior.Control, fine=arm == "fine")
    p.rule = "center"
    if "guard" in arm:
        p.rule = "empirical_guard"
        p.memory.field_type = GuardField
    elif "root" in arm:
        p.rule = "root_neg"
        p.memory.field_type = AnchorField
    p.exclude = "mask" in arm
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def capture(p):
    records = []

    class Trace(audit.Trace):
        def pack(self, g, z):
            raw = super().pack(g, z)
            view = g.regions
            keys = {
                tuple(y)
                for _, _, edges in raw["rows"]
                for y, ev, mass in edges
                if y is not None and ev == 0 and mass > 0
            }
            if g.source_exp is not None and isinstance(view, GuardView):
                # Query only points already in the observed transition graph.
                saved = [[y, view.opened[y]] for y in sorted(keys) if y in view.opened]
            else:
                saved = []
            records.append(saved)
            return raw

    with patch.object(audit, "Trace", Trace):
        r, levels = prior.capture(p)
    for part, opened in zip((u for row in levels for u in row), records, strict=True):
        part["opened"] = opened
    return r, levels


def neutral(p):
    """Same-state diagnostic: zero only positive regional coarse rewards, still absorb."""
    if p.rule == "center":
        _, r = measure(p, "post", mask=True)
    else:
        cls = GuardView if p.rule == "empirical_guard" else AnchorView
        original = cls.anchor

        def zero(view, point):
            v = original(view, point)
            return 0.0 if max(view.width) > 1 and v == 1 else v

        with patch.object(cls, "anchor", zero):
            _, r = measure(p, "post")
    return {k: r[k] for k in ("action", "q", "v", "calls", "cpu", "paths", "contacts")}


def flight(root, c, task, arm):
    p, digest = planner(root, c, task, arm)
    e = p.boundary.env
    twin = shadow(p)
    log = []
    while not e.event(e.s) and e.steps < e.limit:
        d, r = observed(p)
        p.execute(d)
        log.append(dict(**r, state=e.s.copy()))
    zero = neutral(shadow(twin)) if flags(log[0])["strict"] else None
    r, levels = capture(twin)
    for k in ("q", "v", "action", "calls", "contacts", "paths"):
        np.testing.assert_equal(r[k], log[0][k])
    frame = p.boundary.frame
    return dict(
        seed=c,
        task=task,
        arm=arm,
        checkpoint=digest,
        frame=[frame.h, frame.origin],
        log=log,
        event=e.event(e.s),
        initial=levels,
        cost=[r["calls"], r["cpu"]],
        zero=zero,
    )


@contextmanager
def lock_scales(paths):
    """Run the search but replay the reference cumulative exponents in order."""
    original = search.choose_direction
    targets = iter((j, exp) for steps in paths for j, exp in enumerate(steps))

    def choose(p, g, z):
        credit = original(p, g, z)
        j, exp = next(targets)
        assert not j or np.any(g.exp)
        step = np.asarray(exp) - g.exp
        assert np.all(step >= 0) and np.any(step > 0)
        return replace(credit, direction=step, reference=None)

    with patch.object(search, "choose_direction", choose):
        yield


def locked(root, c, t, reference):
    p, digest = planner(root, c, t, "guard")
    assert digest == reference["checkpoint"]
    paths = reference["log"][0]["paths"]
    with lock_scales(paths):
        r, levels = capture(p)
    assert r["paths"] == paths[: len(levels)]
    assert levels[0][0] == reference["initial"][0][0]
    return dict(observation=r, initial=levels, checkpoint=digest)


def job(spec):
    folder, root, c, t, arm = spec
    path = folder / f"{c}_{t}_{arm}.json.gz"
    if path.exists():
        return
    gc.set_threshold(30000, 200, 200)
    f = flight(root, c, t, arm)
    if arm == "root":
        f["locked"] = locked(root, c, t, f)
    _save(path, f)
    print(c, t, arm, f["event"], len(f["log"]), flush=True)


def run(folder, root, arms, workers, groups):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for arm in arms:
        for g in groups:
            frozen(root, g, arm in PRE)
    jobs = [
        (folder, root, c, t, m)
        for c in TEST
        if stream(c) in groups
        for i, t in enumerate(TASKS)
        for m in np.roll(arms, (c + i) % len(arms)).tolist()
    ]
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--groups", nargs="+", choices=TRAIN, default=list(TRAIN))
    a = ap.parse_args()
    run(a.folder, a.root, a.arms, a.workers, a.groups)

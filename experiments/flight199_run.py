"""Frozen paired R199 flights; physical path attribution on separate planning copies."""

import argparse
from copy import copy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import flight198_trace
from experiments.flight197_run import comparison, flags, measure
from experiments.flight199 import (
    CONTROLS,
    DISTANCES,
    MODES,
    ROOT,
    TEST,
    AnchorView,
    Limited,
    make,
    read,
    source,
    witnesses,
)
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from experiments.hover196_trace import Provenance
from namp.feedback import fork
from namp.graph import DEAD, event_of
from namp.training import _digest, _identity, _restore, _save

PRE = (*MODES, *CONTROLS)
POST = tuple("trained_" + m for m in MODES)
ARMS = PRE + POST


@lru_cache(maxsize=8)
def frozen(path):
    # Decode and validate the immutable input once. As in feedback.fork the
    # tensors are read-only; each flight gets independent node flags and keys.
    state = read(path)
    p = make(Limited(199001, DISTANCES[0]), "center")
    _restore(p, state, _identity(p))
    return p, _digest(state)


def planner(root, c, k, arm):
    group = stream(c)
    mode = arm.removeprefix("trained_")
    path = source(group) if arm in PRE else root / mode / group / "learned.json.gz"
    base, digest = frozen(path)
    p = make(Limited(c, DISTANCES[k]), mode)
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [v.copy() for v in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def flight(p, arm):
    e = p.boundary.env
    log = []
    while not e.event(e.s) and e.steps < e.limit:
        codes = []

        def observe(levels, g, phase):
            if phase == "begin" and g is levels[-1]:
                codes.append([h.regions.anchor(h.points[h.root]) or 0 for h in levels])

        p.observe_backup = observe
        d, r = measure(p, "post")
        del p.observe_backup
        assert len(codes) == len(d.passes)
        if not e.steps:
            credit = d.credits[0]
            first = dict(
                paths=r["paths"],
                prior=p.C.prior(credit.matrix, heads=credit.heads).detach().numpy(),
            )
        p.execute(d)
        log.append(
            dict(
                action=d.action,
                calls=r["calls"],
                cpu=r["cpu"],
                codes=codes,
                state=e.s.copy(),
                q=r["q"],
                v=r["v"],
                contacts=r["contacts"],
                exact=r["exact"],
                centers=r["centers"],
                **flags(r),
            )
        )
    f = p.boundary.frame
    return dict(arm=arm, event=e.event(e.s), log=log, first=first, frame=[f.h, f.origin])


def mask(p, mode):
    if mode == "center":
        return measure(p, "post", mask=True)
    old = AnchorView.anchor

    def zero(view, point):
        v = old(view, point)
        return 0.0 if max(view.width) > 1 and v == 1 else v

    with patch.object(AnchorView, "anchor", zero):
        return measure(p, "post")


class Trace(Provenance):
    """The graph converts an ordinary fine zero move to DEAD before traversal."""

    def pack(self, g, z):
        if g.source_exp is None:
            # Adapt only the read-only tracing copy, never the projected laws.
            shadow = copy(g)
            shadow.rows = g.rows.copy()
            for i, j in enumerate(z["selected"]):
                row = g.rows[i][j]
                if (DEAD, 1) in row.prob and row.law != row.prob:
                    ((label, h),) = row.law
                    assert h == 1 and event_of(label) is None and not any(label[1])
                    shadow.rows[i] = g.rows[i].copy()
                    shadow.rows[i][j] = copy(row)
                    shadow.rows[i][j].raw = row.prob
            g = shadow
        return super().pack(g, z)


def capture(p, arm, *, all_passes):
    with patch.object(flight198_trace, "Provenance", Trace):
        return flight198_trace.capture(p, arm, all_passes=all_passes)


def audit(p, episode):
    mode = episode["arm"].removeprefix("trained_")
    log = episode["log"]
    found = [i for i, r in enumerate(log) if r["strict"]]
    hits, costs, support = [], [], []
    for t in range(max([0, *found]) + 1):
        shadow = fork(p) if t in found else None
        if t == 0 or t in found:
            # At the common frozen center chart, retain already known continuous
            # labels for a paired, fixed-geometry audit of all three rules.
            original = None
            if t == 0 and episode["arm"] == "center":
                original = p.attach_values

                def collect(g):
                    if g.source_exp is not None and not support:
                        support.extend(witnesses(p))
                    return original(g)

                p.attach_values = collect
            try:
                d, r, parts = capture(p, "post", all_passes=True)
            finally:
                if original:
                    del p.attach_values
            if t == 0:
                initial = [parts[0], parts[-1]]
            if t in found:
                assert flags(r)["strict"]
                options = [
                    (i, j, v)
                    for i, part in enumerate(parts)
                    for j, v in enumerate(part)
                    if j and v["goal"]
                ]
                i, j, v = min(options, key=lambda a: (len(a[2]["goal"][1]), -a[2]["goal"][0]))
                _, s = mask(shadow, mode)
                hits.append(
                    dict(step=t, iteration=i, level=j, path=v, counter=comparison(r, s))
                )
        else:
            d, r = measure(p, "post")
        costs.append((r["calls"], r["cpu"]))
        recorded = log[t]
        assert all(np.array_equal(r[k], recorded[k]) for k in ("q", "action", "v", "calls"))
        assert r["contacts"] == recorded["contacts"]
        p.execute(d)
    episode.update(initial=initial, hits=hits, audit_costs=costs, support=support)


def run(job):
    folder, root, c, k, arm = job
    path = folder / f"{c}_{k}_{arm}.json.gz"
    if path.exists():
        return
    p, digest = planner(root, c, k, arm)
    episode = flight(p, arm)
    episode.update(seed=c, k=k, checkpoint=digest)
    copy, proof = planner(root, c, k, arm)
    assert proof == digest
    audit(copy, episode)
    _save(path, episode)
    print(c, k, arm, episode["event"], len(episode["log"]), len(episode["hits"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--phase", choices=["pre", "post", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    tasks = {"pre": PRE, "post": POST, "all": ARMS}[args.phase]
    # Rotate job order to balance process warm-up among paired trials.
    jobs = [
        (args.folder, args.root, c, k, m)
        for c in TEST
        for k in range(3)
        for m in np.roll(tasks, (c + k) % len(tasks)).tolist()
    ]
    preload()
    for arm in tasks:
        for c in TEST[:2]:
            planner(args.root, c, 0, arm)
    with get_context("fork").Pool(args.workers) as pool:
        list(pool.imap_unordered(run, jobs))

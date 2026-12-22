"""Paired R204 flight controls. Instrument only a separate first-state replay."""

import argparse
import gc
from collections import Counter
from copy import copy
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import flight199_run as audit
from experiments.flight197 import setup
from experiments.flight199 import AnchorField, Trial
from experiments.flight200_pairs import shadow
from experiments.flight201_run import observed
from experiments.flight203 import Limited
from experiments.flight204 import ROOT, TEST, imported, training_tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import RegionPlanner
from namp.graph import DEAD, event_of
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

ARMS = (
    "pre",
    "fine",
    "base",
    "root",
    "mask",
    "root_mask",
    "plain",
    "root_plain",
    "mask_plain",
    "root_mask_plain",
)


def dead(row):
    return all(label == DEAD for label, h in row.prob)


def suppress(g):
    """Preserve indices, terminal alternatives, mixed masses and all-stop groups."""
    for i, rows in enumerate(g.rows):
        if len(rows) < 2:
            continue
        zeros = [j for j, row in enumerate(rows) if dead(row)]
        if not zeros:
            continue
        for j in zeros:
            # Patch can shrink a previously mixed group back to all-stop.
            score = -np.inf if len(zeros) < len(rows) else -rows[j].cost
            if g.b[i, j] != score:
                g.b[i, j] = score
                g._selection = None
                g._best.pop(i, None)


class Control(Trial):
    def attach_values(self, g):
        if self.rule == "center":
            RegionPlanner.attach_values(self, g)
        else:
            super().attach_values(g)
        if self.exclude and g.source_exp is not None:
            suppress(g)
        return g


@lru_cache(maxsize=4)
def frozen(root, g, pre):
    if pre:
        state = imported(g)[0]
    else:
        log = read(root / g / "training.json.gz")
        assert [(r["seed"], r["task"]) for r in log["episodes"]] == training_tasks(g)
        state = read(root / g / "learned.json.gz")
        assert _digest(state) == log["episodes"][-1]["info"]["after"]["state_sha256"]
    p = setup(Limited(204001, "near"))
    _restore(p, state, _identity(p))
    return p, _digest(state)


def planner(root, c, task, arm, *, parent=False):
    assert arm in ARMS
    base, digest = frozen(root, stream(c), parent or arm == "pre")
    p = setup(Limited(c, task), Control, fine=arm == "fine")
    p.rule = "root_neg" if "root" in arm else "center"
    if p.rule == "root_neg":
        p.memory.field_type = AnchorField
    p.exclude = "mask" in arm
    # Retain exactly the same graph engine in both arms. Only disable insertion.
    p.direct_interpolation = "plain" not in arm
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def counts(g, z):
    out = Counter()
    if g.source_exp is None:
        return {}
    for layer in z["paths"]:
        for i in layer:
            rows = g.rows[i]
            selected = rows[z["selected"][i]]
            empty = dead(selected)
            n = sum(map(dead, rows))
            motion = any(
                event_of(label) is None and any(label[1])
                for row in rows
                for label, h in row.prob
            )
            out["expanded"] += 1
            out["inferred"] += int(selected.inferred)
            out["new"] += int(not g.groups[i])
            out["sole_stop"] += int(n == len(rows))
            out["mixed"] += int(0 < n < len(rows))
            out["stop_alt"] += int(empty and n < len(rows))
            out["stop_motion"] += int(empty and motion)
            out["partial"] += int(
                not empty and any(label == DEAD for label, h in selected.prob)
            )
            assert all(
                label != DEAD or selected.coefficient.get(label, 0) == 0
                for label, h in selected.prob
            )
    return dict(out)


def capture(p):
    stats = []

    class Trace(audit.Trace):
        def pack(self, g, z):
            stats.append(counts(g, z))
            return super().pack(g, z)

    with patch.object(audit, "Trace", Trace):
        _, r, parts = audit.capture(p, "post", all_passes=True)
    for level, x in zip((p for levels in parts for p in levels), stats, strict=True):
        if p.exclude:
            assert not x.get("stop_alt")
        if not p.direct_interpolation:
            assert not x.get("inferred")
        if p.rule == "root_neg" and len(level["exp"]) > 1:
            assert level["root_code"] != -1
        level["stats"] = x
    return r, parts


def flight(root, c, task, arm):
    p, digest = planner(root, c, task, arm)
    e = p.boundary.env
    twin = shadow(p)
    log = []
    while not e.event(e.s) and e.steps < e.limit:
        d, r = observed(p)
        p.execute(d)
        log.append(dict(**r, state=e.s.copy()))
    r, parts = capture(twin)
    for key in ("q", "action", "v", "calls", "contacts", "paths"):
        np.testing.assert_equal(r[key], log[0][key])
    frame = p.boundary.frame
    return dict(
        seed=c,
        task=task,
        arm=arm,
        checkpoint=digest,
        frame=[frame.h, frame.origin],
        log=log,
        event=e.event(e.s),
        initial=parts,
        cost=[r["calls"], r["cpu"]],
    )


def job(spec):
    folder, root, c, task, arm = spec
    path = folder / f"{c}_{task}_{arm}.json.gz"
    if path.exists():
        return
    gc.set_threshold(30000, 200, 200)
    data = flight(root, c, task, arm)
    _save(path, data)
    print(c, task, arm, data["event"], len(data["log"]), flush=True)


def run(folder, root, arms, workers, groups=("a", "b")):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for arm in arms:
        for g in groups:
            frozen(root, g, arm == "pre")
    jobs = [
        (folder, root, c, task, m)
        for c in TEST
        if stream(c) in groups
        for k, task in enumerate(TASKS)
        for m in np.roll(arms, (c + k) % len(arms)).tolist()
    ]
    gc.collect()
    gc.freeze()
    with get_context("fork").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--groups", choices=("a", "b"), nargs="+", default=("a", "b"))
    args = parser.parse_args()
    run(args.folder, args.root, args.arms, args.workers, args.groups)

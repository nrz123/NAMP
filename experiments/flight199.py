"""R199. Flight197 regional anchor adapters and isolated warm-start training."""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197 import CONFIG, DISTANCES, Limited, Training, setup
from experiments.flight198 import ROOT as PARENT
from experiments.flight198 import STREAMS, sampling
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp import RegionPlanner, trajectory
from namp.mapped import MappedField, MappedView
from namp.training import _save, _summary, training_session

ROOT = Path(__file__).resolve().parents[1] / "portability199"
MODES = ("center", "box", "empirical")
CONTROLS = ("box_neg", "empirical_neg", "root_neg")
TRAIN = {"a": range(199001, 199073, 2), "b": range(199002, 199074, 2)}
TEST = range(199201, 199265)


def source(group):
    return PARENT / "apart" / group / "learned.json.gz"


def bounds(frame, width, offset, point):
    """Physical preimage of repeated half-up projection, including the fine half cell."""
    left = np.multiply(width[:6], point[:6]) - offset[:6] - 0.5
    h = np.array(frame.h[:6])
    lo = frame.origin[:6] + h * left
    return lo, lo + h * width[:6]


def covered(env, lo, hi):
    """Classify a whole box. Use its closure to certify success conservatively."""
    a = np.maximum(0.0, np.maximum(lo, -hi))
    b = np.maximum(-lo, hi)

    def unsafe(x):
        return (
            x[0] ** 2 + x[1] ** 2 >= env.boundary_radius**2
            or x[2] >= 1
            or x[3] ** 2 + x[4] ** 2 >= 0.75**2
            or x[5] >= 1
        )

    if unsafe(a):
        return -1
    far = np.maximum(env.goal - lo[:3], hi[:3] - env.goal)
    if not unsafe(b) and far @ far <= env.radius**2:
        return 1
    return None


def witnesses(p):
    """Each distinct handle once. Only current fine graph and its evaluated controls."""
    fine = p.increment.graphs[p.fine_exp]
    ids = {k for group in fine.groups for k in group}
    for group, rows in zip(fine.groups, fine.rows, strict=True):
        ids.update(p.increment.targets[group[0], row.action] for row in rows)
    b = p.boundary
    assert p.plan_root in ids
    return [(b.point(k), b.event(k)) for k in sorted(ids)]


def histogram(data, width, offset):
    """Counts ordered by ordinary, goal, fail (Python index -1)."""
    pts, events = zip(*data)
    keys = (np.array(pts) + offset) // width
    dist = {}
    for pt, code in zip(keys.tolist(), events, strict=True):
        dist.setdefault(tuple(pt), [0, 0, 0])[code] += 1
    return dist


def unanimous(counts):
    n = sum(counts)
    assert n
    return -1 if counts[-1] == n else 1 if counts[1] == n else None


class AnchorView(MappedView):
    def configure(self, mode, graph, data):
        # New dictionaries: previous reverse links may still be referenced by field._store.
        # Neither an event nor a query hit can leak across projection paths or passes.
        self.fixed, self.links = {}, {}
        self.mode = mode
        self.offset = graph.offset
        if mode == "root_neg":
            self.root = graph.points[graph.root]
        self.hist = histogram(data, self.width, self.offset) if data else {}

    def anchor(self, point):
        if max(self.width) == 1:
            return super().anchor(point)
        point = tuple(point)
        if point not in self.fixed:
            f = self.field
            env = f.anchor_at.__self__
            if self.mode == "root_neg":
                # Planning starts only from a live state. Protect its coarse cell
                # for this pass only. Every other cell keeps the center rule.
                value = f.anchor_at(f.frame.physical(self.center(point)))
                if point == self.root and value == -1 and env.event(env.s) == 0:
                    value = None
                self.fixed[point] = value
                return value
            counts = self.hist.get(point)
            if counts:
                value = unanimous(counts)
            else:
                value = covered(env, *bounds(f.frame, self.width, self.offset, point))
            if self.mode.endswith("_neg"):
                # Suppress only unsupported center failures; preserve center positives.
                prior = f.anchor_at(f.frame.physical(self.center(point)))
                value = prior if prior != -1 or value == -1 else None
            self.fixed[point] = value
        return self.fixed[point]


class AnchorField(MappedField):
    view_type = AnchorView

    def __init__(self, *args, anchor_decay=None, **kwargs):
        super().__init__(*args, anchor_decay=anchor_decay, **kwargs)
        self.anchor_batch = None  # The batch endpoint is for centers only.


class Adapter:
    def attach_values(self, graph):
        if graph.source_exp is not None and not hasattr(graph, "regions"):
            fine = self.increment.graphs[self.fine_exp]
            data = None
            if self.rule.startswith("empirical"):
                if not hasattr(fine, "evidence"):
                    fine.evidence = witnesses(self)
                data = fine.evidence
            self.regions.view(graph.exp).configure(self.rule, graph, data)
        return super().attach_values(graph)


class Trial(Adapter, RegionPlanner):
    pass


class Learning(Adapter, Training):
    pass


def make(e, mode, training=False):
    if mode == "center":
        return setup(e, Training if training else RegionPlanner)
    assert mode in (*MODES, *CONTROLS)
    p = setup(e, Learning if training else Trial)
    assert p.memory.field is None
    p.memory.field_type = AnchorField
    p.rule = mode
    return p


def train(job):
    root, mode, group = job
    folder = root / mode / group
    dest = folder / "learned.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    original = _summary(read(source(group)))
    episodes = []
    for i, c in enumerate(TRAIN[group]):
        d = DISTANCES[(i + (group == "b")) % 3]
        e = Limited(c, d)
        p = make(e, mode, training=True)
        Training.costs.clear()
        with training_session(p, dest, source=source(group)) as (info, commit):
            p.explore = True
            with sampling("apart"):
                result = trajectory.collect(p)
            commit()
        episodes.append(
            dict(
                seed=c,
                distance=d,
                window=result,
                info=info,
                metrics=dict(p.metrics),
                costs=Training.costs.copy(),
            )
        )
        _save(
            folder / "training.json.gz",
            dict(config=asdict(CONFIG), mode=mode, original=original, episodes=episodes),
        )
        print(
            mode,
            group,
            c,
            d,
            e.steps,
            e.event(e.s),
            len(result["pairs"]),
            len(result["updates"]),
            len(Training.costs),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers) as pool:
        pool.map(train, [(args.folder, m, g) for m in MODES for g in STREAMS])

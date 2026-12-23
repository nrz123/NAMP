"""R198. Matched trajectory feedback under three offline sampling schedules."""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight197 import CONFIG, DISTANCES, Limited, Training, setup
from experiments.flight197 import ROOT as PARENT
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp import reliability, search, trajectory
from namp.puct import PUCT
from namp.training import _save, _summary, training_session

ROOT = Path(__file__).resolve().parents[1] / "portability198"
MODES = ("standard", "first", "apart")
STREAMS = ("a", "b")
TRAIN = {"a": range(198001, 198073, 2), "b": range(198002, 198074, 2)}
TEST = range(198201, 198249)
ARMS = ("parent", *MODES)


def source(g):
    return PARENT / g / "learned.json.gz"


def alternative(credit, options, order):
    """Only alter the training comparator. Prefer maximum L1 exponent distance."""
    ids = [
        j
        for j in order
        if credit.target[j] == 0 and not np.array_equal(options[j], credit.direction)
    ]
    if not ids:
        return credit
    j = max(ids, key=lambda i: int(np.abs(options[i] - credit.direction).sum()))
    return replace(credit, reference=(j, options[j]))


@contextmanager
def sampling(mode):
    assert mode in MODES
    if mode == "standard":
        yield
        return
    choose = reliability.choose

    def early(d, slot, draw):
        return choose(d, 1, draw)

    direction = search.choose_direction
    rank = PUCT.rank
    ranks = []

    def capture(self, *args, **kwargs):
        result = rank(self, *args, **kwargs)
        ranks.append(result[1])
        return result

    def different(p, g, z):
        credit = direction(p, g, z)
        if credit is None:
            return credit
        order = ranks.pop()
        if any(g.exp) or credit.reference is None:
            return credit
        key = tuple(g.exp)
        if getattr(p, "limit_by_span", False):
            limits = getattr(p, "scale_limits", p.c.max_exp)
            key = (key, tuple(search.span_limits(g, z, limits)))
        opts = p.increment.slots[key][0]
        return alternative(credit, opts, order.tolist())

    with (
        patch.object(reliability, "choose", early),
        patch.object(PUCT, "rank", capture) if mode == "apart" else nullcontext(),
        patch.object(search, "choose_direction", different)
        if mode == "apart"
        else nullcontext(),
    ):
        yield
    assert not ranks


def train(job):
    root, mode, group = job
    folder = root / mode / group
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "learned.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    original = _summary(read(source(group)))
    episodes = []
    for i, c in enumerate(TRAIN[group]):
        d = DISTANCES[(i + (group == "b")) % 3]
        e = Limited(c, d)
        p = setup(e, Training)
        Training.costs.clear()
        with training_session(p, dest, source=source(group)) as (info, commit):
            p.explore = True
            with sampling(mode):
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

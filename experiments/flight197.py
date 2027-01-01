"""Continue both hover learning streams on sparse, terminal-only flight."""

import argparse
import signal
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from time import process_time

from experiments.hover180 import CAP, CFG, read, snapshot
from experiments.hover180_run import Meter
from experiments.hover181 import LIMIT, expired
from experiments.hover181_warm import preload
from experiments.hover191 import BLEND
from namp import RegionPlanner, trajectory
from namp.coordinates import FineFrame
from namp.training import _identity, _save, _summary, training_session
from scenarios.flight197 import DISTANCES, Flight

ROOT = Path(__file__).resolve().parents[1] / "portability197"
CONFIG = replace(CFG, fit=False)
TEST = range(197201, 197249)
TRAIN = {"a": range(197001, 197049, 2), "b": range(197002, 197050, 2)}


class Limited(Meter, Flight):
    """Charge the 57 cold queries to the first decision."""

    def begin(self):
        self.start_calls = self.calls - self.steps if self.steps else 0
        self.ceiling = self.start_calls + getattr(self, "call_budget", CAP)


def setup(
    e, cls=RegionPlanner, fine=False, *, legacy_regions=True, replay_r209=False, config=CONFIG
):
    """Reproduce the historical protocol unless the current regional rules are requested."""
    begin = process_time()
    cfg = replace(config, max_scales=1) if fine else config
    p = cls(
        e,
        cfg,
        engine="direct",
        control=BLEND,
        direct_interpolation=True,
        legacy_regions=legacy_regions,
        anchor_decay=None,  # Historical flight experiments through R222.
        replay_r209=replay_r209,
        replay_r213=True,
        center_on_state=False,
        limit_by_span=False,  # Historical Flight197–212 direction menus.
    )
    b = p.boundary
    assert not b._states and not b._points and not b._local
    b.frame = FineFrame([v["width"] for v in b.precision], b.frame.origin)
    p.start_cost = process_time() - begin
    return p


class Training(RegionPlanner):
    # All forks of one training process append to the same budget log.
    costs = []

    def plan(self, *, alternative_level=None):
        e = self.boundary.env
        e.begin()
        cold = self.start_cost if e.steps == 0 else 0.0
        limit = getattr(e, "cpu_budget", LIMIT)
        assert cold < limit
        prev = signal.signal(signal.SIGPROF, expired)
        t = process_time()
        signal.setitimer(signal.ITIMER_PROF, limit - cold)
        try:
            d = super().plan(alternative_level=alternative_level)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGPROF, prev)
        cpu = process_time() - t + cold
        n = e.calls - e.steps - e.start_calls
        if n > getattr(e, "call_budget", CAP) or cpu > limit:
            raise RuntimeError("training decision exceeded budget")
        Training.costs.append([n, cpu])
        return d


def transfer(group, folder):
    state = read(snapshot(group))
    identity = _identity(setup(Limited(TRAIN[group].start, DISTANCES[0])))
    # Verify all representation and simulator fields, including the actual action order.
    old = state["identity"]
    assert old["task"] == "Hover180" and all(old[k] == identity[k] for k in old if k != "task")
    initial = dict(state, identity=identity)
    path = folder / "imported.json.gz"
    _save(path, initial)
    assert read(path) == initial
    return path, _summary(state)


def train(job):
    root, group = job
    folder = root / group
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "learned.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    source, original = transfer(group, folder)
    logs = []
    for i, seed in enumerate(TRAIN[group]):
        distance = DISTANCES[(i + (group == "b")) % 3]
        e = Limited(seed, distance)
        p = setup(e, Training)
        Training.costs.clear()
        with training_session(p, dest, source=source) as (info, commit):
            p.explore = True
            window = trajectory.collect(p)
            commit()
        logs.append(
            dict(
                seed=seed,
                distance=distance,
                window=window,
                info=info,
                metrics=dict(p.metrics),
                costs=Training.costs.copy(),
            )
        )
        _save(
            folder / "training.json.gz",
            dict(config=asdict(CONFIG), original=original, episodes=logs),
        )
        print(
            group,
            seed,
            distance,
            e.steps,
            e.event(e.s),
            len(window["pairs"]),
            len(window["updates"]),
            len(Training.costs),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(2) as pool:
        pool.map(train, [(args.folder, x) for x in TRAIN])

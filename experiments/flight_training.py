"""R211–R214 share the same 14-episode continuation and isolated worker protocol."""

import argparse
import gc
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

from experiments.flight197 import Training
from experiments.flight198 import sampling
from experiments.flight209 import GROUPS
from experiments.hover180 import CAP, read
from experiments.hover181 import LIMIT
from experiments.hover181_warm import preload
from namp import RegionPlanner, trajectory
from namp.signed import SignedPlanning
from namp.training import _digest, _exclusive, _identity, _restore, _save, _snapshot, _summary
from scenarios.flight203 import TASKS


class Train(SignedPlanning, Training):
    pass


class Frozen(SignedPlanning, RegionPlanner):
    pass


def _episode(base, p, updates):
    """Continue the learned weights and tree, with a new optimizer and region field."""
    e = p.boundary.env
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch
    p.tree = base.tree
    p.legacy = base.legacy
    for node in p.tree.values():
        node.restored = True
    p.successful_directions = [a.copy() for a in base.successful_directions]
    p.explore = True
    Training.costs.clear()
    with sampling("apart"):
        window = trajectory.collect(p)
    updates += len(window["updates"])
    return dict(
        event=e.event(e.s),
        window=window,
        metrics=dict(p.metrics),
        costs=Training.costs.copy(),
        updates=updates,
        contexts=len(p.tree),
    )


def _run_jobs(worker, jobs, workers):
    ctx = get_context("fork")
    live = {}
    failures = []
    gc.freeze()
    try:
        while jobs or live:
            while jobs and len(live) < workers:
                args = jobs.pop(0)
                proc = ctx.Process(target=worker, args=args)
                proc.start()
                live[proc.sentinel] = (proc, args)
            for fd in wait(list(live)):
                proc, args = live.pop(fd)
                proc.join()
                if proc.exitcode:
                    failures.append((args, proc.exitcode))
                    print("interrupted", failures[-1], flush=True)
                proc.close()
    finally:
        gc.unfreeze()
    if failures:
        raise RuntimeError(failures)


@dataclass
class FlightStudy:
    arms: tuple
    test: range
    source: Path
    source_arm: str
    config: Callable
    make: Callable
    previous_load: Callable | None = None  # R211 reads R210 using its own loader.
    checkpoints: tuple = (7,)
    flags: Callable = lambda arm: {}
    banks: dict = field(default_factory=dict, init=False)
    episode: Callable | None = None

    def tasks(self, group):
        offset = GROUPS.index(group)
        first = self.test.start - 200 + offset
        names = tuple(TASKS)
        return [(first + 2 * i, names[(i + offset) % len(names)]) for i in range(14)]

    def metadata(self, arm, group, start):
        return dict(
            arm=arm,
            group=group,
            original=start,
            config=asdict(self.config(arm)),
            limit=LIMIT,
            cap=CAP,
            **self.flags(arm),
        )

    def load(self, folder, arm):
        state = read(folder / "learned.json.gz")
        report = read(folder / "training.json.gz")
        info = report["end"] if "end" in report else report["episodes"][-1]["after"]
        assert _digest(state) == info["state_sha256"]
        p = self.make(self.test.start, "near", arm, RegionPlanner)
        _restore(p, state, _identity(p))
        return p, info

    def worker(self, root, arm, group):
        # Each worker owns exactly one continuation. The parent stays read-only and
        # fork isolates all tensors, including visits of previously learned nodes.
        if self.previous_load is None:
            gc.set_threshold(30000, 200, 200)
        else:
            gc.disable()
        folder = root / arm / group
        folder.mkdir(parents=True, exist_ok=True)
        with _exclusive(folder / "train.lock"):
            self.run_stream(folder, arm, group)

    def run_stream(self, folder, arm, group):
        base, start = self.banks[group]
        identity = _identity(base)
        tasks = self.tasks(group)
        dest = folder / "learned.json.gz"
        log = folder / "training.json.gz"
        progress = folder / "halfway.json.gz"
        meta = self.metadata(arm, group, start)
        if log.exists():
            r = read(log)
            assert all(r[k] == v for k, v in meta.items())
            assert len(r["episodes"]) == len(tasks)
            assert _digest(read(dest)) == r["end"]["state_sha256"]
            return
        history = []
        updates = start["c_updates"]
        if progress.exists():
            r = read(progress)
            assert all(r[k] == v for k, v in meta.items())
            history = r["episodes"]
            assert [(d["seed"], d["task"]) for d in history] == tasks[: len(history)]
            if self.checkpoints == (7,):
                assert len(history) == 7
            base = self.make(self.test.start, "near", arm, RegionPlanner)
            assert _digest(r["state"]) == r["digest"]
            updates = _restore(base, r["state"], _identity(base))
            del r
            # The resumed tree has the same lifetime as a forked source. Do not
            # traverse all archived nodes in an unrelated timed planning step.
            gc.collect()
            gc.freeze()
        for seed, task in tasks[len(history) :]:
            gc.collect()
            p = self.make(seed, task, arm)
            assert _identity(p) == identity
            if self.episode is None:
                rec = _episode(base, p, updates)
            else:
                p, rec = self.episode(base, p, updates)
            history.append(dict(seed=seed, task=task, **rec))
            assert p.branch == start["branches"] + len(history)
            window, costs = rec["window"], rec["costs"]
            print(
                arm,
                group,
                seed,
                task,
                p.boundary.env.steps,
                rec["event"],
                len(window["pairs"]),
                len(window["updates"]),
                len(costs),
                max((t[1] for t in costs), default=None),
                flush=True,
            )
            base = p
            # _snapshot counts the last episode's updates itself.
            if len(history) in self.checkpoints or len(history) == len(tasks):
                state = _snapshot(p, _identity(p), updates)
                if len(history) < len(tasks):
                    _save(
                        progress,
                        dict(**meta, episodes=history, state=state, digest=_digest(state)),
                    )
                    del state
            updates = rec["updates"]
        end = _summary(state)
        assert end["c_updates"] == updates and end["visits"] == start["visits"] + 2 * sum(
            len(r["window"]["pairs"]) for r in history
        )
        _save(dest, state)
        _save(log, dict(**meta, episodes=history, end=end))
        progress.unlink(missing_ok=True)
        print("saved", arm, group, end["c_updates"], end["visits"], flush=True)

    def train(self, root, arms, groups, workers):
        if workers < 1:
            raise ValueError("workers must be positive")
        first = self.previous_load is None
        if not first:
            gc.disable()
        preload()
        loader = self.previous_load or self.load
        for g in groups:
            if first or g not in self.banks:
                self.banks[g] = loader(self.source / g, self.source_arm)
            print("loaded", g, flush=True)
            gc.collect()
        groups = list(dict.fromkeys(groups))
        selected = [a for a in self.arms if a in arms]
        jobs = [(root, a, g) for g in groups for a in selected]
        if first:  # R211 originally scheduled the most expensive arms first.
            jobs = [(root, a, g) for a in reversed(selected) for g in groups]
        try:
            _run_jobs(self.worker, jobs, workers)
        finally:
            self.banks.clear()

    def main(self, description):
        ap = argparse.ArgumentParser(description=description)
        ap.add_argument("folder", type=Path)
        ap.add_argument("--arms", nargs="+", choices=self.arms, default=self.arms)
        ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
        ap.add_argument("--workers", type=int, default=4)
        a = ap.parse_args()
        if a.workers < 1:
            ap.error("workers must be positive")
        self.train(a.folder, a.arms, a.groups, a.workers)

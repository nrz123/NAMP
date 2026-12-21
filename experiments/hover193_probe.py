"""Off-clock comparison of two ways to advance exactly the same coarse graph."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import process_time_ns
from types import SimpleNamespace
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover180 import CAP
from experiments.hover180_run import Meter
from experiments.hover181_warm import preload
from experiments.hover184 import describe, settings
from experiments.hover193 import BLEND, FRESH
from namp.diffusion import ForwardChain
from namp.replay import ReusingModel
from namp.training import _save, training_session


def fresh_chain(g, p, lower):
    use = g.plan_select()
    chain = ForwardChain(g.root)
    for _ in range(p.c.depth):
        if not chain.mass:
            break
        chain.advance(g, use)
    return chain.save(p, g, use)


def profile(case):
    samples = []
    project = ReusingModel.project_chain

    def paired(g, p, lower):
        # Only the production result enters real planning. Time warm policy
        # selection, with an empty transition cache at entry to each method.
        z = project(g, p, lower)
        scratch = SimpleNamespace(c=p.c, metrics=Counter(), chain_cache={})
        times = [[], []]
        for j in range(32):
            for k in (0, 1) if j % 2 == 0 else (1, 0):
                method = (fresh_chain, project)[k]
                with patch.object(g, "_transitions", {}):
                    start = process_time_ns()
                    r = method(g, scratch, lower)
                    elapsed = process_time_ns() - start
                if j == 0:
                    assert dict(r, selected=tuple(r["selected"])) == dict(
                        z, selected=tuple(z["selected"])
                    )
                if j >= 2:
                    times[k].append(elapsed)
        n = scratch.metrics["coarse_prefix_reused"]
        assert n % 32 == 0
        samples.append(
            dict(
                slot=len(samples),
                steps=len(z["paths"]),
                prefix=n // 32,
                repeat_ns=median(times[0]),
                reuse_ns=median(times[1]),
            )
        )
        return z

    cfg, cls = settings("off_none")
    with (
        patch.object(
            trial, "Planner", partial(cls, engine="direct", control=BLEND, reuse=True)
        ),
        patch.object(trial, "CFG", cfg),
    ):
        e = Meter(case)
        p, _ = trial.setup(e, "auto")
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=trial.snapshot(trial.stream(case))) as (
            info,
            _,
        ),
    ):
        assert info["loaded"] and not p.explore
        p.branch += 1
        e.ceiling = CAP
        with patch.object(ReusingModel, "project_chain", paired):
            d = p.plan()
        return dict(case=case, decision=describe(p, d)["decision"], samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    _save(folder / "probe.json.gz", [profile(c) for c in FRESH])

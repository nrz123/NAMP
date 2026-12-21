"""Instrument identical planning calls separately from the closed-loop CPU tests."""

import cProfile
import csv
import pstats
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover180 import CAP
from experiments.hover180_run import Meter
from experiments.hover181_warm import preload
from experiments.hover184 import settings
from experiments.hover185 import ROOT
from namp.training import training_session

TRACK = {
    ("coordinates.py", "integer_vector"),
    ("regions.py", "_address"),
    ("regions.py", "_latest"),
    ("regions.py", "lookup"),
    ("sampling.py", "label"),
    ("sampling.py", "raw_row"),
    ("fine.py", "_cached_row"),
    ("fine.py", "_make_row"),
    ("fine.py", "assemble"),
    ("fine.py", "_fit_control"),
    ("graph.py", "plan_select"),
    ("diffusion.py", "advance"),
    ("graph.py", "_index_row"),
    ("hover180.py", "event"),
    ("hover180.py", "transition"),
    ("incremental.py", "patch"),
    ("planner.py", "plan"),
    ("search.py", "choose_direction"),
    ("regression.py", "coarse_to_fine"),
    ("fine.py", "build"),
}


def profile(
    engine, *, track=TRACK, cases=(184103, 184121, 184151), arm="off_root", cpu_clock=None
):
    from functools import partial

    cfg, cls = settings(arm)
    pr = cProfile.Profile() if cpu_clock is None else cProfile.Profile(cpu_clock)
    signatures = []
    with (
        patch.object(trial, "Planner", partial(cls, engine=engine)),
        patch.object(trial, "CFG", cfg),
    ):
        for c in cases:
            e = Meter(c)
            p, _ = trial.setup(e, "auto")
            with (
                TemporaryDirectory() as tmp,
                training_session(p, Path(tmp) / "r.gz", source=trial.snapshot(trial.stream(c))),
            ):
                p.branch += 1
                for i in range(5):
                    e.ceiling = (e.calls - e.steps if i else 0) + CAP
                    pr.enable()
                    a, d, _, stop, _, _ = trial.decide(e, p, None, None, None)
                    pr.disable()
                    assert stop is None
                    signatures.append((a, d.candidates))
                    p.execute(d)
                    if e.event(e.s):
                        break
    s = pstats.Stats(pr).strip_dirs()
    rows = [(engine, "total", "total", s.total_calls, s.total_tt, s.total_tt)]
    for (file, _, func), (_, n, t, cum, _) in sorted(s.stats.items()):
        if (file, func) in track:
            rows.append((engine, file, func, n, t, cum))
    return rows, signatures


if __name__ == "__main__":
    preload()
    ref, a = profile("reference")
    mat, b = profile("matrix")
    assert a == b
    print("matched action and Q", len(a))
    with (ROOT / "profile.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["engine", "module", "function", "calls", "self_seconds", "inclusive_seconds"]
        )
        writer.writerows(ref + mat)

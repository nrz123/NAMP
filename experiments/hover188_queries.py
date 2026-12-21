"""Count R187 ordinary queries on every delivered step, outside the CPU trials."""

import argparse
from multiprocessing import get_context
from unittest.mock import patch

from benchmarks.flight_trials import verify_csv
from experiments import hover181 as trial
from experiments.hover180 import read
from experiments.hover181_warm import preload
from experiments.hover184 import run
from experiments.hover188 import CASES, ROOT
from namp.regions import RegionField
from namp.training import _digest


def count_queries(c):
    saved = read(ROOT / f"{c}.json.gz")["data"]["long"]
    latest, decide = RegionField._latest, trial.decide
    per_step = []

    def lookup(f, center):
        per_step[-1] += 1
        return latest(f, center)

    def untimed(e, p, rng, center, allowance):
        per_step.append(0)
        with patch.object(RegionField, "_latest", lookup):
            return decide(e, p, rng, center, None)

    with patch.object(trial, "decide", untimed):
        observed = run(c, "on_all", "long", engine="batch")
    assert observed["source"] == saved["batch"]["source"]
    prev = {}
    rows = []
    for i, (n, check, ref, opt) in enumerate(
        zip(
            per_step,
            observed["records"],
            saved["batch"]["records"],
            saved["mapped"]["records"],
            strict=True,
        ),
        1,
    ):
        for k in ("stop", "calls", "state", "action", "decision", "revision", "work"):
            assert _digest(check.get(k)) == _digest(ref.get(k)) == _digest(opt.get(k)), (
                c,
                i,
                k,
            )
        if ref["stop"]:
            assert ref["stop"] == "calls"
            break
        cur = opt["mapping"]
        delta = {k: v - prev.get(k, 0) for k, v in cur.items()}
        rows.append(dict(case=c, step=i, before=n, **delta))
        prev = cur
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = [r for group in pool.imap(count_queries, CASES) for r in group]
    verify_csv(ROOT, "flight_queries", rows, args.save)
    print(
        "verified", len(rows), "decisions", sum(r["before"] for r in rows), "reference lookups"
    )

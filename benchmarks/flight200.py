"""Re-integrate all flights and substitutions, and rebuild or check R200 tables."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from benchmarks import flight198_feedback as feedback198
from benchmarks.flight197 import table
from benchmarks.flight200_cases import case
from benchmarks.flight200_cost import totals, training
from benchmarks.flight200_metrics import (
    closed,
    effects,
    menus,
    sensitivity,
    takeover,
    transitions,
)
from experiments.flight197 import DISTANCES
from experiments.flight200 import ROOT, TEST, TRAIN, source
from experiments.flight200_actions import sample
from experiments.hover180 import read
from namp.training import _digest


def feedback(root):
    with patch.multiple(
        feedback198,
        source=source,
        TRAIN=TRAIN,
        TEST=TEST,
        MODES=("center",),
        boot=lambda runs: (),
    ):
        data = feedback198.feedback(root)
    del data["sampling_intervals"]
    return data


def collect(root, folder, workers):
    out = feedback(root)
    digests = {}
    for g in TRAIN:
        digests[g, "pre"] = _digest(read(source(g)))
        digests[g, "post"] = _digest(read(root / "center" / g / "learned.json.gz"))
        assert digests[g, "post"] != digests[g, "pre"]
    flights, decisions, goals, actions = [], [], [], []
    selection = {}
    budget = list(training(root))
    with get_context("fork").Pool(workers) as pool:
        for f, r, h, a, selected, costs in pool.imap(
            case, [(root, folder, c, digests) for c in TEST]
        ):
            flights.extend(f)
            decisions.extend(r)
            goals.extend(h)
            actions.extend(a)
            selection.update(selected)
            budget.extend(costs)
    assert len(flights) == 12 * len(TEST)
    assert len(decisions) == sum(r["steps"] for r in flights if r["arm"] in ("pre", "post"))
    assert len(goals) == sum(r["coarse"] for r in decisions)
    scheduled = sample(selection)
    assert len(scheduled) == len(actions)
    assert scheduled == {
        (r["seed"], DISTANCES.index(r["distance"]), r["step"] - 1): r["subset"] for r in actions
    }
    contacts = list(transitions(decisions))
    out.update(
        flights=flights,
        budgets=list(totals(budget)),
        summary=list(closed(flights)),
        effects=list(effects(decisions)),
        sensitivity=list(sensitivity(decisions)),
        contacts=contacts,
        takeover=list(takeover(contacts)),
        actions=actions,
        menu=list(menus(actions)),
    )
    for arm in ("pre", "post"):
        out["goals_" + arm] = [r for r in goals if r["arm"] == arm]
        for k, d in enumerate(DISTANCES):
            out[f"decisions_{arm}_{k}"] = [
                r for r in decisions if r["distance"] == d and r["arm"] == arm
            ]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    for name, rows in collect(args.root, args.stage, args.workers).items():
        table(args.root / (name + ".csv"), rows, bool(args.stage))
        print(name, len(rows))

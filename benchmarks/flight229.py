"""Paired budgeted flights and continuous-path diagnostics for R229."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight226 import Audit, measure
from experiments import flight228, flight229
from experiments.flight207_shadow import PrivateNodes
from experiments.hover181_warm import preload
from namp.witness import measured_returns
from scenarios.flight203 import TASKS

COUNTERS = (
    "refinement_calls",
    "refined_faces",
    "rescued_votes",
    "recovered_faces",
    "review_calls",
    "physical_fallbacks",
    "avoided_failure",
    "no_safe_control",
    "review_changes",
    "witness_decisions",
    "review_window_stops",
    "fine_overlap_root",
    "coarse_overlap_root",
    "measured_goal",
    "chosen_measured_goal",
)


class Check(Audit):
    def _build_levels(self, *args):
        levels, path, rescan = super()._build_levels(*args)
        for g in levels:
            if g.regions.anchor(g.points[g.root]) == 1:
                key = "coarse_overlap_root" if g.source_exp is not None else "fine_overlap_root"
                self.metrics[key] += 1
        return levels, path, rescan

    def _choose_action(self, *args):
        d = super()._choose_action(*args)
        sim = self.boundary
        hits = measured_returns(
            self.plan_root,
            self.row_cache,
            self.increment.targets,
            sim.event,
            self.layer_decay,
            min(self.c.depth, sim.env.limit - sim.env.steps),
        )
        self.metrics["measured_goal"] += int(bool(hits))
        self.metrics["chosen_measured_goal"] += int(d.action in hits)
        return d


def flight(base, seed, task, arm, closed):
    if arm == "light":
        p = flight229.make(seed, task, Check, review_horizon=4, refinement_cap=32)
    else:
        api = {"R228": flight228, "R229": flight229}[arm]
        p = api.make(seed, task, Check)
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    assert not p.limit_by_span
    for _ in range(p.boundary.env.limit if closed else 1):
        previous = p.metrics.copy()
        row = measure(p, arm, distinct=True, max_draws=2 if arm == "R228" else 4)
        stats = p.metrics - previous
        for k in (
            "interface_draws",
            "interface_hits",
            "passage_only_votes",
            "span_stops",
            *COUNTERS,
        ):
            row[k] = stats[k]
        assert row["span_stops"] == 0 and row["interface_hits"] <= row["interface_draws"]
        if not row["cut"] and arm != "R228":
            assert row["refinement_calls"] <= p.refinement_cap
            assert row["review_calls"] <= (p.review_horizon - 1) * (len(p.actions) + 1)
            assert not row["fine_overlap_root"]
        yield row
        if row["cut"] or row["event"]:
            break


def main(root, stream, group, light=False):
    preload()
    rows = []
    for parity in [0, 1] if stream == "both" else [int(stream == "b")]:
        base = restore(root, 226101 + parity)
        gc.collect()
        for start in {
            "screen": (226101, 226103, 226105),
            "recheck": (226107,),
            "fresh": (229101, 229103, 229105),
        }[group]:
            seed = start + parity
            for index, task in enumerate(TASKS):
                arms = ["light"] if light else ["R228", "R229"]
                if (seed + index) % 2:
                    arms.reverse()
                for arm in arms:
                    rows.extend(flight(base, seed, task, arm, group != "screen"))
        del base
        gc.collect()
    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--stream", choices=("a", "b", "both"), default="both")
    ap.add_argument("--group", choices=("screen", "recheck", "fresh"), default="screen")
    ap.add_argument("--light", action="store_true", help="run the smaller R229 profile only")
    main(**vars(ap.parse_args()))

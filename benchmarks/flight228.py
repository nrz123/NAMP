"""Reproduce the two-stream screen, closed-loop check and offline edge audit."""

import argparse
import csv
import gc
import sys
from collections import Counter
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight226 import Audit, measure
from experiments import flight227, flight228
from experiments.flight207_shadow import PrivateNodes
from experiments.hover181_warm import preload
from namp.fixed_grid import Window
from namp.passage import PassageUpdates
from namp.shared_faces import SampledPassage
from scenarios.flight203 import TASKS


def controller(base, seed, task, arm):
    if arm == "R227":
        p = flight227.make(seed, task, Audit)
    elif arm == "R228-wide":
        p = flight228.make(seed, task, Audit, rules=flight228.DEFAULT)
    elif arm in ("R228", "R228-full"):
        p = flight228.make(seed, task, Audit, full_controls=arm == "R228-full")
    else:
        raise ValueError(arm)
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    return p


def flights(base, seed, task, arm, closed):
    p = controller(base, seed, task, arm)
    n = len(getattr(p, "probe_actions", p.actions))
    assert not p.limit_by_span
    for _ in range(p.boundary.env.limit if closed else 1):
        previous = p.metrics.copy()
        row = measure(p, arm, distinct=True)
        stats = p.metrics - previous
        for k in ("interface_draws", "interface_hits", "passage_only_votes", "span_stops"):
            row[k] = stats[k]
        assert row["span_stops"] == 0
        assert row["passage_only_votes"] <= row["interface_hits"] <= row["interface_draws"]
        if not row["cut"]:
            assert row["face_calls"] % n == 0
            assert (
                row["face_calls"] + row["translated_predictions"]
                == n * stats["interface_sources"]
            )
        yield row
        if row["cut"] or row["event"]:
            break


class Traced(SampledPassage):
    def ballots(self, planner, exp, faces):
        faces = list(faces)
        outcomes = list(super().ballots(planner, exp, faces))
        planner.checked.append((exp, faces, outcomes))
        return iter(outcomes)


def coverage(base, seed, task):
    """Audit the original selections in a separate run, outside the timing comparison."""
    p = controller(base, seed, task, "R228")
    p.span, p.fine, p.coarse = 0.0, [], []
    p.checked = []
    p.updates_factory = Traced
    p.boundary.env.begin()
    p.plan()
    ref = flight227.make(seed, task)
    ref.window = Window(ref)
    env = ref.boundary.env
    env.begin()
    oracle = PassageUpdates()
    count = Counter()
    for exp, faces, outcomes in p.checked:
        all_votes = oracle.ballots(ref, exp, faces)
        for out, expected in zip(outcomes, all_votes, strict=True):
            assert out[:3] == expected[:3]
            sampled, full = out[-1], expected[-1]
            count["faces"] += 1
            count["full_edges"] += any(full)
            count["kept_edges"] += any(sampled)
            count["same_weight"] += sum(map(bool, sampled)) == sum(map(bool, full))
            for a, b in zip(sampled, full, strict=True):
                count["votes"] += 1
                count["full_hits"] += bool(b)
                count["kept_hits"] += bool(a)
                count["label_changes"] += bool(a) and a != b
                assert not a or b
    assert count["kept_hits"] == p.metrics["interface_hits"]
    assert count["votes"] == p.metrics["interface_draws"]
    count["ref_calls"] = env.calls - 57
    count["sample_calls"] = p.metrics["face_calls"]
    assert count["ref_calls"] * len(p.probe_actions) == count["sample_calls"] * len(p.actions)
    return dict(seed=seed, task=task, **count)


def main(root, stream, group):
    preload()
    rows = []
    for parity in [0, 1] if stream == "both" else [int(stream == "b")]:
        base = restore(root, 226101 + parity)
        gc.collect()
        holdout = group == "holdout"
        for start in (226107,) if holdout else (226101, 226103, 226105):
            seed = start + parity
            for index, task in enumerate(TASKS):
                if group == "coverage":
                    rows.append(coverage(base, seed, task))
                    continue
                arms = (
                    ["R227", "R228"] if holdout else ["R227", "R228", "R228-wide", "R228-full"]
                )
                offset = (seed + index) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    rows.extend(flights(base, seed, task, arm, holdout))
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
    ap.add_argument("--group", choices=("screen", "holdout", "coverage"), default="screen")
    main(**vars(ap.parse_args()))

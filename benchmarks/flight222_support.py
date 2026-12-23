"""Offline first-pass transport audit on the same 112 starts. No action is executed."""

import csv
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from benchmarks.flight221_verify import save
from experiments.flight222 import ARMS, TEST, make
from experiments.flight_training import Frozen
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp import search
from namp.conditional import GroupFrontier
from namp.propagation import Frontier
from scenarios.flight203 import TASKS


class End(Exception):
    pass


def measure(seed, task, arm):
    stats = dict(
        arm=arm,
        seed=seed,
        task=task,
        frontiers=0,
        triples=0,
        pairs=0,
        vertices=0,
        max_error=0.0,
        dropped_at_root=0.0,
    )
    p = make(seed, task, arm, Frozen)
    p.boundary.env.begin()
    original = GroupFrontier.__init__

    def audit(layer, g, chain, selected):
        original(layer, g, chain, selected)
        ref = Frontier(g, chain, selected)
        assert layer.targets == ref.targets
        np.testing.assert_array_equal(layer.mass, ref.mass)
        f = layer.factors
        assert len(f.links) + len(f.end) == len(ref.targets)
        for (_, r), j in f.links.items():
            err = abs(np.prod(f.factors(j)) - ref.mass[j])
            stats["max_error"] = max(stats["max_error"], float(err))
            assert err < 1e-12
        stats["frontiers"] += 1
        stats["triples"] += len(f.links)
        stats["pairs"] += len(f.xv)
        stats["vertices"] += len(f.x) + len(f.v) + len(f.r)
        if stats["frontiers"] == 1:
            # Directly compare all incoming unknown branches with the
            # restricted candidate set, before the global point cap.
            old = ref.admissions()[0]
            original_stats = layer.stats
            layer.stats = original_stats.copy()
            new = layer.admissions()[0]
            layer.stats = original_stats
            stats.update(
                root_candidates=len(old),
                root_admissible=len(new),
                dropped_at_root=sum(old.values()) - sum(new.values()),
            )

    def stop(planner, g, z):
        m = [sum(k.values()) for k in z["layers"]]
        stats.update(
            fine=g.n,
            depth=len(m) - 1,
            area=sum(m[1:]),
            mass1=m[1] if len(m) > 1 else 0.0,
            depth01=max(i for i, v in enumerate(m) if v >= 0.01),
            depth05=max(i for i, v in enumerate(m) if v >= 0.05),
            span=max(search.chain_span(g, z)),
            calls=planner.boundary.env.calls,
        )
        raise End

    with (
        patch.object(search, "choose_direction", stop),
        patch.object(GroupFrontier, "__init__", audit),
    ):
        try:
            p.plan()
        except End:
            pass
    assert "fine" in stats
    return stats


def main(root):
    preload()
    out = []
    for s in TEST:
        for task in TASKS:
            for arm in ARMS[1:]:
                rec = measure(s, task, arm)
                out.append(rec)
    save(root / "support.csv", out)


def check(root):
    with (root / "support.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(TEST) * len(TASKS) * 2
    out = []
    assert {(r["arm"], int(r["seed"]), r["task"]) for r in rows} == {
        (a, s, t) for a in ARMS[1:] for s in TEST for t in TASKS
    }
    for a in ARMS[1:]:
        subset = [r for r in rows if r["arm"] == a]
        metrics = {
            k: mean(float(r[k]) for r in subset)
            for k in subset[0]
            if k not in ("arm", "seed", "task", "max_error")
        }
        out.append(
            dict(
                arm=a,
                n=len(subset),
                **metrics,
                max_error=max(float(r["max_error"]) for r in subset),
                beyond2=sum(float(r["span"]) > 2 for r in subset),
            )
        )
    for row in rows:
        arm, s, task = row["arm"], row["seed"], row["task"]
        d = read(root / "trials" / arm / f"{s}_{task}.json.gz")
        if arm == "exact":
            base = read(root / "trials" / "split" / f"{s}_{task}.json.gz")
            if base["log"]:
                one = base["log"][0]["policy"][0]
                assert (
                    int(row["fine"]) == one["nodes"]
                    and int(row["depth"]) == len(one["widths"]) - 1
                )
                assert abs(float(row["area"]) - sum(one["mass"][0][1:])) < 1e-10
        if d["log"]:
            one = d["log"][0]["policy"][0]
            assert (
                int(row["fine"]) == one["nodes"] and int(row["depth"]) == len(one["widths"]) - 1
            )
            assert abs(float(row["area"]) - sum(one["mass"][0][1:])) < 1e-10

    save(root / "support_summary.csv", out)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)

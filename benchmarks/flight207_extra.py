"""Re-integrate the complete coarse and delayed first-hit menus without double counting."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmarks import flight207_menu as menu
from benchmarks import flight207_stats as stats
from benchmarks.flight197 import table
from benchmarks.flight207_distance import consistency, read
from experiments.flight207 import ROOT, TRAIN
from experiments.flight207_extra import population, remaining
from experiments.flight207_menu import sample
from experiments.hover180 import read as load
from experiments.hover181 import stream
from namp.training import _save


def key(x):
    return tuple(x[k] for k in ("seed", "task", "step", "group"))


def verify(root, raw):
    labels = defaultdict(list)
    for r in read(root, "timing"):
        seq = labels[int(r["seed"]), r["task"]]
        assert len(seq) == int(r["step"])
        seq.append(r["group"])
    chosen = population(labels)
    needed = remaining(labels)
    original = set(sample(labels))
    entries = {}
    for g in TRAIN:
        path = root / g / "extra.json.gz"
        ix = [k for k in needed if stream(k[0]) == g]
        if raw:
            _save(path, [load(raw / f"{c}_{t}_{i}_menu.json.gz") for c, t, i, _ in ix])
        data = load(path)
        assert [key(x) for x in data] == ix
        for x in load(root / g / "menus.json.gz"):
            assert key(x) in original
            if key(x) in chosen:
                data.append(x)
        for x in data:
            assert key(x) not in entries
            entries[key(x)] = x
    assert set(chosen) == set(entries)
    rows = defaultdict(list)
    last = None
    for k in chosen:
        c, t, i, group = k
        if c != last:
            trials = load(root / "trials" / f"{c}.json.gz")
            last = c
        a, b, cost = menu.verify(trials[t], entries[k])
        rows["actions"].extend(a)
        rows["winds"].extend(b)
        if k not in original:
            rows["cost"].append(cost)
    assert len(rows["cost"]) == len(needed)
    stats.menus(rows, stats.weights(), one_per_seed=False)
    for name in ("cost", "actions", "winds", "accuracy", "retest"):
        table(root / f"extra_{name}.csv", rows[name], bool(raw))
    both = consistency(read(root, "extra_actions"), read(root, "extra_winds"))
    table(root / "extra_consistency.csv", both, bool(raw))
    print(
        "New cost peak",
        max(r["max_cpu"] for r in rows["cost"]),
        max(r["max_calls"] for r in rows["cost"]),
    )
    print("Extended checks passed", len(chosen), len(needed), len(chosen) - len(needed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    args = ap.parse_args()
    verify(args.root, args.stage)

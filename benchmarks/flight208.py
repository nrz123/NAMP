"""R208. Create compact trial archives or verify their contents against saved tables."""

import argparse
import gzip
from collections import defaultdict
from pathlib import Path

from benchmarks import flight203_feedback as feedback
from benchmarks.flight197 import table
from benchmarks.flight208_cases import compare, episode
from benchmarks.flight208_stats import effects, summarize
from experiments.flight208 import ROOT, TRAIN, protocol
from experiments.flight208_run import PRIMARY, SECONDARY, SPLITS
from experiments.hover180 import read
from namp.training import _encode
from scenarios.flight203 import TASKS


def archive(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(_encode(obj), compresslevel=6, mtime=0))


def verify_seed(root, raw, split, c, keys, modes):
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        archive(
            path, {t: {m: read(raw / f"{c}_{t}_{m}.json.gz") for m in modes} for t in TASKS}
        )
    data = read(path)
    assert set(data) == set(TASKS)
    rows = defaultdict(list)
    for t in TASKS:
        bank = data[t]
        assert set(bank) == set(modes)
        hit = bank["full"]["log"][0]["probe"]["hit"]
        for m in modes:
            row, states = episode(split, c, t, m, bank[m], keys, hit)
            rows["flights"].append(row)
            if m == "full":
                probes, clocks, bill = compare(split, c, t, bank, states)
                rows["alternatives"].extend(probes)
                rows["signals"].extend(clocks)
                rows["audit_cost"].append(bill)
        if "prob" in bank:
            for r, x in zip(bank["prob"]["log"], bank["resume"]["log"], strict=True):
                assert r == dict(x, cpu=r["cpu"])
    return rows


def verify(root, raw=None):
    rows = defaultdict(list)
    keys = {}
    with protocol(feedback):
        for group in TRAIN:
            probes, runs, _, keys[group] = feedback.verify(root, group)
            rows["training"].extend(runs)
            rows["feedback"].extend(probes)
    for split, cases in SPLITS.items():
        modes = PRIMARY + SECONDARY if split == "screen" else PRIMARY
        for c in cases:
            part = verify_seed(root, raw, split, c, keys, modes)
            for k, v in part.items():
                rows[k].extend(v)
        print(split, len(cases), flush=True)
    rows["summary"], rows["paired"] = summarize(rows["flights"])
    rows["effects"] = list(effects(rows["alternatives"]))
    for name, items in rows.items():
        chunk = 2400 if name == "flights" else 7000 if name == "signals" else len(items)
        for i in range(0, len(items), chunk):
            suffix = f"_{i // chunk + 1}" if chunk < len(items) else ""
            table(root / f"{name}{suffix}.csv", items[i : i + chunk], raw is not None)
        print(name, len(items), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--raw", type=Path)
    a = ap.parse_args()
    verify(a.root, a.raw)

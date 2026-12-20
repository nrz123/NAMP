"""R162。长期续训的验证曲线、最终配对检验与独立方向损失。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.sparse import csr_matrix

from experiments.endurance import ARCHIVE, CFG, GROUPS, PHASES, START, TASKS, TEST
from experiments.endurance_eval import FINAL, VALID_PHASES, design
from namp.attention import AttentionPriorC

from .endurance_data import archive, control, pack, records
from .flight_trials import verify_csv
from .learning import paired_summary
from .reliable import probe_gap


def selection(rows, t, g):
    return [
        r for r in rows if (t == "all" or r["task"] == t) and (g == "all" or r["stream"] == g)
    ]


GROUPINGS = [("all", "all"), *((t, "all") for t in TASKS), *(("all", g) for g in START)]


def learning(rows):
    for phase in PHASES[1:]:
        original = phase in ("original32", "matched")
        arm = "original" if original else "reliable"
        n = 300 if phase == "matched" else (32 if original else int(phase[1:]))
        stage = [r for r in rows if r["arm"] == arm and r["episode"] <= n]
        for t, g in GROUPINGS:
            batch = selection(stage, t, g)
            yield dict(
                phase=phase,
                task=t,
                stream=g,
                n=len(batch),
                effective=sum(x["updates"] > 0 for x in batch),
                pairs=sum(x["pairs"] for x in batch),
                priority=sum(x["priority"] for x in batch),
                updates=sum(x["updates"] for x in batch),
                weight=sum(x["weight"] for x in batch),
                calls=sum(x["calls"] + x["pair_calls"] for x in batch),
            )


def summary(rows):
    for split, phases in (("valid", VALID_PHASES), ("test", FINAL)):
        for phase in phases:
            stage = [r for r in rows if r["split"] == split and r["phase"] == phase]
            for t, g in GROUPINGS:
                batch = selection(stage, t, g)
                yield dict(
                    split=split,
                    phase=phase,
                    task=t,
                    stream=g,
                    n=len(batch),
                    successes=sum(r["success"] for r in batch),
                    discounted=mean(r["discounted"] for r in batch),
                    calls=sum(r["calls"] for r in batch),
                    steps=sum(r["steps"] for r in batch),
                )


def contrast(data, old, new):
    for c in TEST:
        for t, g in GROUPS:
            a, pa = data[t, g, c, old]
            b, pb = data[t, g, c, new]
            first = next(
                (k for k, (x, y) in enumerate(zip(pa, pb), 1) if x["action"] != y["action"]),
                None,
            )
            yield dict(
                old=old,
                new=new,
                case=c,
                task=t,
                stream=g,
                return_delta=b["discounted"] - a["discounted"],
                success_delta=b["success"] - a["success"],
                first=first,
            )


@torch.no_grad()
def scores(folder, models):
    """标签固定在续训前后续策略上。两条流分别打分，不能把标签样本数翻倍。"""
    nets = {}
    for key, (_, w) in models.items():
        net = AttentionPriorC(3, CFG.c_window, CFG.seed)
        net.restore_weights(w)
        nets[key] = net
    for row in records(folder, "probe"):
        t, c = row["task"], row["case"]
        assert row["source"] == models[t, row["stream"], "initial"][0]
        gaps = probe_gap(row, design)
        if gaps is None:
            continue
        assert len(gaps) == 3
        gap = mean(gaps)
        use = abs(gap) > CFG.rank_min
        stable = all(abs(d) > CFG.rank_min and gap * d > 0 for d in gaps)
        diff = torch.tensor(np.subtract(row["target"], row["other"]))
        x = csr_matrix(row["matrix"])
        heads = torch.tensor(row["heads"])
        for g in START:
            for phase in PHASES:
                margin = float(nets[t, g, phase](x, heads=heads) @ diff)
                hit = (float(gap * margin > 0) + 0.5 * int(margin == 0)) if use else None
                if phase == "initial":
                    baseline = hit
                yield dict(
                    task=t,
                    case=c,
                    origin=row["stream"],
                    iteration=row["iteration"],
                    stream=g,
                    phase=phase,
                    gap1=gaps[0],
                    gap2=gaps[1],
                    gap3=gaps[2],
                    gap=gap,
                    active=int(use),
                    stable=int(stable),
                    margin=margin,
                    hit=hit,
                    change=hit - baseline if use else None,
                    loss=(1 - hit) * abs(gap) if use else None,
                )


def directions(rows):
    filters = {
        "all": lambda r: True,
        "stable": lambda r: r["stable"],
        "first": lambda r: r["iteration"] == 1,
        "second": lambda r: r["iteration"] == 2,
    }
    for subset, keep in filters.items():
        for phase in PHASES:
            stage = [r for r in rows if r["phase"] == phase and r["active"] and keep(r)]
            for t, g in GROUPINGS:
                batch = selection(stage, t, g)
                if not batch:
                    continue
                yield dict(
                    subset=subset,
                    phase=phase,
                    task=t,
                    stream=g,
                    n=len(batch),
                    hits=sum(r["hit"] for r in batch),
                    better=sum(r["change"] > 0 for r in batch),
                    worse=sum(r["change"] < 0 for r in batch),
                    loss=mean(r["loss"] for r in batch),
                    signed_margin=mean(float(np.sign(r["gap"])) * r["margin"] for r in batch),
                )


def audit(folder, run=None):
    if run:
        pack(folder, run)
    tables = defaultdict(list)
    models = archive(folder, tables)
    tables["learning"] = list(learning(tables["train"]))
    data = {}
    for split in ("valid", "test"):
        for r, steps in control(folder, split, models):
            tables["episodes"].append(r)
            if split == "test":
                data[r["task"], r["stream"], r["case"], r["phase"]] = r, steps
    tables["summary"] = list(summary(tables["episodes"]))
    for old in ("initial", "original32", "matched"):
        batch = list(contrast(data, old, "r32"))
        tables["pairs"].extend(batch)
        for stats in paired_summary(batch, tasks=TASKS, tests=TEST):
            tables["paired"].append(dict(old=old, new="r32", **stats))
    tables["scores"] = list(scores(folder, models))
    tables["directions"] = list(directions(tables["scores"]))
    for name, rows in tables.items():
        for row in rows:
            for key, x in row.items():
                if isinstance(x, float):
                    assert np.isfinite(x)
                    row[key] = round(x, 12)
        verify_csv(folder, name, rows, bool(run))
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

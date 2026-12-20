"""R161。分别检验冻结控制、独立 C 网络排序和同种子配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.sparse import csr_matrix

from benchmarks.flight_trials import verify_csv
from benchmarks.learning import paired_summary
from benchmarks.ranking import check_trace, differences
from benchmarks.reliable_data import checkpoint, episodes, pack, training
from experiments.diverse import read
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import tape
from experiments.reliable import ARCHIVE, ARMS, CFG, PHASES, TASKS, TEST, TRAIN, source
from experiments.reliable_probes import CASES, design
from namp.attention import AttentionPriorC
from namp.reliability import combine
from namp.training import _digest


def probe_gap(row, layout=design):
    """固定旧策略生成的一对方向，标签只来自独立测试后缀。"""
    t, c = row["task"], row["case"]
    g, step, i, seeds = layout(t, c)
    assert row["stream"] == g and row["iteration"] == i
    env = TASKS[t][0](c)
    for u in row["prefix"]:
        assert not env.event(env.s) and env.steps < step
        env.step(u)
    assert env.s.tolist() == row["state"]
    if env.event(env.s):
        assert "main" not in row
        return None
    assert env.steps == step and row["picked"] != row["alternate"]
    gaps = []
    for z, a, b in zip(seeds, row["main"], row["alt"], strict=True):
        assert z == a["seed"] == b["seed"]
        for path in (a, b):
            env.s = np.array(row["state"])
            env.steps = step
            env.noise = tape(env, z)
            check_trace(env, path)
        _, delta = differences(a["rewards"], b["rewards"], env.limit - step, env.gamma)
        gaps.append(float(np.mean(delta)))
    return gaps


@torch.no_grad()
def probe_scores(folder):
    """两条流分别打分。只比较 C 在固定方向上的分数，不将树的历史收益混入。"""
    models = {}
    sources = {}
    for t in TASKS:
        for g in TRAIN:
            for phase in PHASES:
                state = read(source(folder, t, g, phase))
                net = AttentionPriorC(3, CFG.c_window, CFG.seed)
                net.restore_weights(state["weights"])
                models[t, g, phase] = net
                if phase == "before":
                    sources[t, g] = _digest(state)
    ids = [(t, c) for c in CASES for t in TASK_ORDER]
    for (t, c), row in zip(ids, read(folder / "probes.json.gz"), strict=True):
        assert (t, c) == (row["task"], row["case"])
        assert row["source"] == sources[t, row["stream"]]
        gaps = probe_gap(row)
        if gaps is None:
            continue
        diff = torch.tensor(np.subtract(row["target"], row["other"]))
        gap = mean(gaps)
        for g in TRAIN:
            for phase in PHASES:
                logits = models[t, g, phase](
                    csr_matrix(row["matrix"]), heads=torch.tensor(row["heads"])
                )
                margin = float(logits @ diff)
                use = abs(gap) > CFG.rank_min
                hit = float(gap * margin > 0) + 0.5 * int(margin == 0) if use else None
                yield dict(
                    task=t,
                    case=c,
                    origin=row["stream"],
                    iteration=row["iteration"],
                    stream=g,
                    phase=phase,
                    gap_a=gaps[0],
                    gap_b=gaps[1],
                    gap=gap,
                    active=int(use),
                    margin=margin,
                    hit=hit,
                    loss=(1 - hit) * abs(gap) if use else None,
                )


def directions(rows):
    for g in (*TRAIN, "all"):
        data = [r for r in rows if r["active"] and (r["stream"] == g or g == "all")]
        prior = [r for r in data if r["phase"] == "before"]
        for phase in PHASES:
            batch = [r for r in data if r["phase"] == phase]
            assert [(r["task"], r["case"], r["stream"]) for r in batch] == [
                (r["task"], r["case"], r["stream"]) for r in prior
            ]
            yield dict(
                stream=g,
                phase=phase,
                n=len(batch),
                original_wins=sum(r["gap"] > 0 for r in batch),
                hits=sum(r["hit"] for r in batch),
                changed=sum(x["hit"] != y["hit"] for x, y in zip(prior, batch, strict=True)),
                loss=mean(r["loss"] for r in batch) if batch else None,
                signed_margin=mean(float(np.sign(r["gap"])) * r["margin"] for r in batch)
                if batch
                else None,
            )


def contrast_tests(data):
    for c in TEST:
        for t in TASKS:
            for g in TRAIN:
                for old, new in (
                    ("before", "original"),
                    ("before", "reliable"),
                    ("original", "reliable"),
                ):
                    a, pa = data[c, t, g, old]
                    b, pb = data[c, t, g, new]
                    first = next(
                        (
                            k
                            for k, (x, y) in enumerate(zip(pa, pb), 1)
                            if x["action"] != y["action"]
                        ),
                        None,
                    )
                    yield dict(
                        task=t,
                        case=c,
                        stream=g,
                        old=old,
                        new=new,
                        return_delta=b["discounted"] - a["discounted"],
                        success_delta=b["success"] - a["success"],
                        first=first,
                    )


def leave_one(feedback):
    """以另外两次复测预测留出的方向标签，只重新计分，不在测试轨迹上训练。"""
    records = defaultdict(list)
    for r in feedback:
        if r["arm"] != "reliable":
            continue
        gaps = [r["observed"], r["retest1"], r["retest2"]]
        for j, test in enumerate(gaps):
            if abs(test) <= CFG.rank_min:
                continue
            other = gaps[:j] + gaps[j + 1 :]
            gap, confidence = combine(other)
            for name, x, scale in (
                ("one", other[0], 0.5),
                ("one", other[1], 0.5),
                ("mean", gap, 1.0),
                ("weighted", gap, confidence),
            ):
                if abs(x) <= CFG.rank_min:
                    continue
                w = (
                    scale
                    * abs(x)
                    / (CFG.rank_scale + abs(x))
                    * (0.25 if r["entries"] == 1 else 1.0)
                )
                records[name].append((w, test if x > 0 else -test))
    for name, rows in records.items():
        total = sum(w for w, _ in rows)
        yield dict(
            method=name,
            mass=total,
            wrong_mass=sum(w for w, y in rows if y < 0) / total,
            loss=sum(w * max(0.0, -y) for w, y in rows) / total,
            gain=sum(w * y for w, y in rows) / total,
        )


def training_totals(train, feedback):
    for arm in ARMS:
        for t in (*TASKS, "all"):
            runs = [x for x in train if x["arm"] == arm and (t == "all" or x["task"] == t)]
            batch = [x for x in feedback if x["arm"] == arm and (t == "all" or x["task"] == t)]
            yield dict(
                arm=arm,
                task=t,
                n=len(runs),
                effective=sum(bool(x["updates"]) for x in runs),
                pairs=len(batch),
                priority=sum(r["priority"] for r in batch),
                attempts=sum(r["count"] for r in batch),
                updates=sum(r["active"] for r in batch),
                weight=sum(x["weight"] for x in batch),
                conflicts=sum(x["conflict"] for x in batch) if arm == "reliable" else None,
                reversed=sum(x["reversed"] for x in batch) if arm == "reliable" else None,
                calls=sum(x["calls"] for x in runs),
                pair_calls=sum(x["pair_calls"] for x in runs),
            )


def audit(folder, run=None, probes=None):
    if run:
        pack(folder, run, probes)
    tables = defaultdict(list)
    for arm in ARMS:
        for t in TASKS:
            for g in TRAIN:
                tables["checkpoints"].append(checkpoint(folder, t, g, arm))
                for log, pairs in training(folder, t, g, arm):
                    tables["train"].append(log)
                    tables["feedback"].extend(pairs)
    tables["learning"] = list(training_totals(tables["train"], tables["feedback"]))
    tables["leave_one"] = list(leave_one(tables["feedback"]))
    data = {}
    for row, steps in episodes(folder):
        tables["episodes"].append(row)
        data[row["case"], row["task"], row["stream"], row["phase"]] = row, steps
    tables["pairs"] = list(contrast_tests(data))
    for old, new in (("before", "original"), ("before", "reliable"), ("original", "reliable")):
        batch = [r for r in tables["pairs"] if r["old"] == old and r["new"] == new]
        for r in paired_summary(batch, tasks=TASKS, tests=TEST):
            tables["paired"].append(dict(old=old, new=new, **r))
    for g in (*TRAIN, "all"):
        for t in (*TASKS, "all"):
            for phase in PHASES:
                batch = [
                    r
                    for r in tables["episodes"]
                    if r["phase"] == phase
                    and (g == "all" or r["stream"] == g)
                    and (t == "all" or r["task"] == t)
                ]
                tables["summary"].append(
                    dict(
                        task=t,
                        stream=g,
                        phase=phase,
                        n=len(batch),
                        successes=sum(r["success"] for r in batch),
                        discounted=mean(r["discounted"] for r in batch),
                        calls=sum(r["calls"] for r in batch),
                        steps=sum(r["steps"] for r in batch),
                        hits=sum(r["hits"] for r in batch),
                    )
                )
    tables["scores"] = list(probe_scores(folder))
    tables["directions"] = list(directions(tables["scores"]))
    for key, rows in tables.items():
        for r in rows:
            for k, v in r.items():
                if isinstance(v, float):
                    assert np.isfinite(v)
                    r[k] = round(v, 12)
        verify_csv(folder, key, rows, bool(run))
        print(key, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path, nargs=2, metavar=("RUN", "PROBES"))
    args = parser.parse_args()
    audit(args.folder, *(args.pack or ()))

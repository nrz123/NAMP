"""Audit R215 at matched initial states. Treat the seven tasks of a seed as a cluster."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks import flight_archive
from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import diagnose
from benchmarks.flight212 import channels, cutoffs
from benchmarks.flight213 import geometry
from benchmarks.flight214 import audit_actions
from experiments.flight209 import GROUPS
from experiments.flight215 import ARMS, ROOT, SOURCE, TEST, config, study
from experiments.flight215_run import PHASES
from experiments.hover180 import read
from experiments.hover181 import stream
from scenarios.flight203 import TASKS

METRICS = ("success", "z_exit", "xy_exit", "attitude_exit", "timeout", "strict", "cutoff")


def check(data, banks, lost, seed, task, arm):
    row = summary("trials", seed, task, arm, data, banks)
    assert not row["over_steps"] and not row["repeat_increments"]
    row.update(diagnose(data))
    row["cutoff"] = int((arm, seed, task) in lost)
    row["strict"] = row["success"] * (1 - row["cutoff"])
    row["timeout"] = int(not data["event"])
    counts = Counter()
    for s in data["log"]:
        geometry(s, "centered")
        channels(s, "scalar")
        counts.update(audit_actions(s, "r214"))
        counts["fine_blocked"] += int(bool(s["blocked"]))
        counts["coarse_blocked"] += int(bool(s["coarse_blocked"]))
        counts["selected_blocked"] += int(17 in s["blocked"])
    row.update(counts)
    return row


def compare(a, b):
    """Stop comparing decisions as soon as the physical histories separate."""
    assert a["env"] == b["env"]
    out = dict(seed=a["seed"], task=a["task"], first_score=0, first_action=0, prefix=0)
    for i, (x, y) in enumerate(zip(a["log"], b["log"]), 1):
        out["prefix"] = i
        if not out["first_score"] and not np.allclose(x["post"], y["post"], atol=1e-10, rtol=0):
            out["first_score"] = i
        if x["action"] != y["action"]:
            out["first_action"] = i
            break
        assert x["state"] == y["state"]
    if not out["first_action"]:
        assert len(a["log"]) == len(b["log"]) and a["event"] == b["event"]
    return out


def describe(rows):
    for group, task in [
        ("all", "all"),
        *((g, "all") for g in GROUPS),
        *(("all", t) for t in TASKS),
    ]:
        for arm in ARMS:
            cases = [
                r
                for r in rows
                if r["arm"] == arm
                and group in ("all", r["group"])
                and task in ("all", r["task"])
            ]
            sums = {
                k: sum(r[k] for r in cases)
                for k in (
                    *METRICS,
                    "steps",
                    "calls",
                    "cpu",
                    "no_safe_move",
                    "fine_blocked",
                    "coarse_blocked",
                    "selected_blocked",
                    "unsafe_choice",
                    "restored_hits",
                )
            }
            yield dict(
                group=group,
                task=task,
                arm=arm,
                n=len(cases),
                **sums,
                avg_calls=sums["calls"] / sums["steps"],
                avg_cpu=sums["cpu"] / sums["steps"],
                max_calls=max(r["max_calls"] for r in cases),
                max_cpu=max(r["max_cpu"] for r in cases),
            )


def paired(pairs):
    """Stratified seed bootstrap, conditional on the two training streams."""
    rng = np.random.default_rng(215)
    weights = np.zeros((20000, len(TEST)))
    for group in GROUPS:
        idx = [i for i, c in enumerate(TEST) if stream(c) == group]
        weights[:, idx] = rng.multinomial(len(idx), [1 / len(idx)] * len(idx), len(weights))
    assert [(a["seed"], a["task"]) for a, b in pairs] == [(s, t) for s in TEST for t in TASKS]
    for cohort in ("all", "first_complete"):
        mask = np.array([cohort == "all" or not (a["cutoff"] or b["cutoff"]) for a, b in pairs])
        den = weights @ mask.reshape(len(TEST), -1).sum(axis=1)
        assert np.all(den > 0)
        for key in METRICS if cohort == "all" else ("success", "z_exit", "timeout"):
            values = np.array([(a[key], b[key]) for a, b in pairs])
            x, y = values[mask].T
            changes = (values[:, 1] - values[:, 0]) * mask
            draws = weights @ changes.reshape(len(TEST), -1).sum(axis=1) / den
            low, high = np.quantile(draws, [0.025, 0.975])
            yield dict(
                cohort=cohort,
                metric=key,
                n=len(x),
                r214=x.sum(),
                negative=y.sum(),
                added=(y > x).sum(),
                removed=(y < x).sum(),
                both=(x * y).sum(),
                change=(y - x).mean(),
                ci_low=low,
                ci_high=high,
            )


def audit(root, phase, banks):
    folder = root / phase
    lost = cutoffs(folder)
    rows, differences = {}, {}
    for group in GROUPS:
        records = [flight_archive.pack(folder, "trials", group, a, test=TEST) for a in ARMS]
        keys = [(s, t) for s in TEST if stream(s) == group for t in TASKS]
        for (c, t), bundle in zip(keys, zip(*records, strict=True), strict=True):
            differences[c, t] = compare(*bundle)
            rows[c, t] = [
                check(d, banks, lost, c, t, a) for d, a in zip(bundle, ARMS, strict=True)
            ]
    pairs = [rows[c, t] for c in TEST for t in TASKS]
    flat = [r for pair in pairs for r in pair]
    assert sum(r["cutoff"] for r in flat) == len(lost)
    for a, b in pairs:
        d = differences[a["seed"], a["task"]]
        for key in ("success", "z_exit", "timeout", "cutoff"):
            d[key + "_delta"] = b[key] - a[key]
    save_table(folder / "flights.csv", flat)
    save_table(folder / "prefix.csv", list(differences.values()))
    save_table(folder / "summary.csv", list(describe(flat)))
    save_table(folder / "paired.csv", list(paired(pairs)))
    print(phase, len(pairs), "pairs", sum(r["steps"] for r in flat), "decisions", flush=True)


def evaluate(root, phases):
    assert config(ARMS[0]) == config(ARMS[1])
    start = {g: read(SOURCE / g / "training.json.gz")["end"]["state_sha256"] for g in GROUPS}
    for phase in phases:
        if phase == "frozen":
            banks = {("trials", a, g): start[g] for a in ARMS for g in GROUPS}
        else:
            banks = flight_archive.training(root, study, digests=True)
        audit(root, phase, banks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    args = ap.parse_args()
    evaluate(args.folder, args.phases)

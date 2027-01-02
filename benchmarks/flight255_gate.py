"""Exploratory gates on the one common decision. No online savings are inferred."""

import argparse
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read as decode
from benchmarks.flight250_effects import estimate, read
from benchmarks.flight255 import COLUMNS, SCOPES
from benchmarks.flight255_repeats import effects


def groups(d):
    z = d["stress_pair"]
    q = d["ready"]
    i = q["rows"][z["initial"]][0]
    hits = {
        idx: (gap, slack)
        for idx, gap, slack, _ in d["discovery"]["hits"] + d["advance"]["hits"]
    }
    gap, slack = hits[i]
    return {
        "all": True,
        "time": slack <= 1,
        "clearance": gap < 0.24,
        "either": slack <= 1 or gap < 0.24,
        "both": slack <= 1 and gap < 0.24,
    }


def key(r):
    return r["scene"], int(r["seed"]), r["task"]


def audit(source, out):
    info = {}
    for (n, s, t, _), rows in trials((source / "traces").glob("R255_*.csv"), COLUMNS).items():
        for r in rows:
            if r["full"] != "1":
                continue
            d = decode(r)
            z = d.get("stress_pair", {})
            if z.get("reason") == "tested":
                info[n, s, t] = (groups(d), z["calls"])
            break
    pairs = [r for r in read(source, "pairs") if r["reference"] == "Budget"]
    assert {key(r) for r in pairs if int(r["action_step"])} <= info.keys()
    costs = {(key(r), r["arm"]): int(r["calls"]) for r in read(source, "episodes")}
    summaries = []
    rechecks = []
    repeats = read(source / "repeats", "episodes")
    for group in ("all", "time", "clearance", "either", "both"):
        kept = {k: cost for k, (g, cost) in info.items() if g[group]}
        subset = [
            dict(r, seed=int(r["seed"]), gain=int(r["gain"])) for r in repeats if key(r) in kept
        ]
        if subset:
            rechecks.append(dict(rule=group, **effects(subset)))
        changes = []
        total = before = 0
        for r in pairs:
            k = key(r)
            used = k in kept
            before += costs[k, "Budget"]
            total += costs[k, "R255" if used else "Budget"]
            changes.append(
                dict(
                    seed=k[1],
                    reference="Budget",
                    comparison=group,
                    cut=0,
                    action_step=int(r["action_step"]) if used else 0,
                    gain=int(r["gain"]) if used else 0,
                )
            )
        summaries.append(
            dict(
                **estimate(changes, SCOPES),
                tested=len(kept),
                stress_calls=sum(kept.values()),
                episode_calls=total,
                change_calls=total - before,
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "gates.csv", summaries)
    write(out / "gates_repeated.csv", rechecks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    audit(args.source, args.output)

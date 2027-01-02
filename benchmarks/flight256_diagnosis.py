"""Measure failure coverage and the consequences of changing a root action."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight250_effects import read
from benchmarks.flight256_repeats import ARMS, REPEATS


def key(r):
    return r["scene"], int(r["seed"]), r["task"]


def stage(r):
    if not r:
        return "fast"
    if r["reason"] != "tested":
        return r["reason"]
    if r["backup"] == "settled":
        return "settled"
    return "reversed" if int(r["reversed"]) else "confirmed"


def label(r):
    if int(r["reversed"]):
        return "restore_incumbent" if int(r["held_switch"]) else "take_rival"
    if int(r["reranked"]):
        return "agree_rival"
    return "skip_old_change"


def coverage(first, outcomes):
    # Hold and R256 have identical inputs to the optional successor search.
    groups = defaultdict(list)
    for k, row in outcomes.items():
        groups[stage(first.get(k))].append(row)
        groups["all"].append(row)
    for group, rows in sorted(groups.items()):
        failed = [r for r in rows if r["R256"] != "success"]
        counts = Counter(r["R256"] for r in failed)
        yield dict(
            stage=group,
            n=len(rows),
            failed=len(failed),
            post=counts["post"],
            limit=counts["limit"],
            boundary=counts["boundary"],
            held_failures=sum(r["Hold"] != "success" for r in rows),
            gained=sum(r["Hold"] != "success" and r["R256"] == "success" for r in rows),
            lost=sum(r["Hold"] == "success" for r in failed),
            other_namp_success=sum(
                any(r[a] == "success" for a in ("R254", "Budget", "R255", "Hold"))
                for r in failed
            ),
            d24_success=sum(r["D24"] == "success" for r in failed),
            s12_success=sum(r["S12"] == "success" for r in failed),
            failed_everywhere=sum("success" not in r.values() for r in failed),
        )


def wind_effects(first, episodes):
    groups = defaultdict(list)
    for r in episodes:
        k = key(r)
        f = first[k]
        group = label(f)
        groups[group].append(r)
        if int(f["reversed"]):
            groups["all_reversals"].append(r)
    for name, rows in sorted(groups.items()):
        ref = (
            "R255"
            if name == "skip_old_change"
            else "Budget"
            if name == "agree_rival"
            else "Hold"
        )
        assert all(int(r[ref + "_different"]) for r in rows)
        changes = Counter()
        for r in rows:
            gain = int(r["R256"] == "success") - int(r[ref] == "success")
            changes[gain] += 1
        counts = Counter(key(r) for r in rows)
        assert set(counts.values()) == {REPEATS}
        yield dict(
            group=name,
            reference=ref,
            tasks=len(counts),
            pairs=len(rows),
            gained=changes[1],
            lost=changes[-1],
            net=changes[1] - changes[-1],
            **{a: sum(r[a] == "success" for r in rows) for a in ARMS},
        )


def forecasts(source):
    checks = defaultdict(dict)
    end = {}
    calls = defaultdict(dict)
    for f in (source / "traces").glob("R256_*.csv"):
        with f.open(newline="") as fp:
            for r in csv.DictReader(fp):
                step = int(r["step"])
                end[key(r)] = max(step, end.get(key(r), 0))
                calls[key(r)][step] = int(r["calls"])
                if r["cut"] or not r["audit"]:
                    continue
                z = json.loads(r["audit"]).get("forecast")
                if z:
                    checks[key(r)][step] = z
    return checks, end, calls


def later(checks, end, calls, first, outcomes):
    """First failed conditional prior, and first search with no forecast hit."""
    for k, out in sorted(outcomes.items()):
        entries = sorted(checks[k].items())
        missed = [i for i, z in entries if not z["prior_hit"]]
        empty = [i for i, z in entries if not z["hits"]]
        previous = dict(entries).get(empty[0] - 1) if empty else None
        before = bool(previous and previous["hits"])
        yield dict(
            scene=k[0],
            seed=k[1],
            task=k[2],
            stage=stage(first.get(k)),
            outcome=out["R256"],
            forecasts=len(entries),
            misses=len(missed),
            empty=len(empty),
            first_miss=missed[0] if missed else 0,
            first_empty=empty[0] if empty else 0,
            end=end[k],
            lead=end[k] - empty[0] if empty else "",
            empty_calls=calls[k][empty[0]] if empty else "",
            previous_forecast=int(before),
            previous_gap=previous["gap"] if before else "",
            previous_slack=18 - empty[0] - previous["steps"] if before else "",
            remaining_at_empty=(17 - empty[0]) if empty else 0,
            d24=out["D24"],
            s12=out["S12"],
        )


def warning(checks):
    # Evaluate information available before the next disturbance. Only
    # consecutive forecast pairs strictly before or up to the first zero.
    groups = defaultdict(Counter)
    for _, seq in sorted(checks.items()):
        for i, z in sorted(seq.items()):
            if not z["hits"]:
                break
            if i + 1 not in seq:
                continue
            late = int(z["steps"] == 17 - i)
            tight = int(z["gap"] < 0.22)
            groups[late, tight].update(decisions=1, next_empty=int(not seq[i + 1]["hits"]))
    for (late, tight), counts in sorted(groups.items()):
        yield dict(no_slack=late, low_gap=tight, **counts)


def run(source, out):
    first = {key(r): r for r in read(source, "first")}
    outcomes = defaultdict(dict)
    for r in read(source, "episodes"):
        outcomes[key(r)][r["arm"]] = r["outcome"]
    assert len(outcomes) == 960
    checks, end, calls = forecasts(source)
    write(out / "warning.csv", list(warning(checks)))
    write(out / "later.csv", list(later(checks, end, calls, first, outcomes)))
    write(out / "coverage.csv", list(coverage(first, outcomes)))
    write(out / "switches.csv", list(wind_effects(first, read(source / "repeats", "episodes"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.folder, args.out)

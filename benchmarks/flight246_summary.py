"""Recheck decisions, all physical outcomes, interface costs and effective spans."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

from benchmarks import flight242_costs as costs
from benchmarks import flight242_summary as paired
from benchmarks import flight243_summary as timed
from benchmarks import flight245_summary as old
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_recheck import run as retry
from benchmarks.flight240_summary import read
from benchmarks.flight245 import cases as previous
from benchmarks.flight246 import ARMS, COLUMNS, COUNTS, SEEDS, STRESS, cases, flight

REFS = (ARMS,)
FIELDS = (*paired.FIELDS, *timed.EXTRA, *old.EXTRA, *COUNTS, "depth", "span", "fine_calls")


def audit_episode(key, cls, arm, rows, details, *, guarded=False):
    # Both arms have the identical R245 recovery, timing and wind contract.
    extra = []
    result = old.audit_episode(key, cls, "R245", rows, extra, guarded=guarded)
    details.extend(dict(r, arm=arm) for r in extra)
    result["arm"] = arm
    counts = Counter()
    for r in rows:
        counts["fine_calls"] += int(r["fine_calls"])
        if r["cut"] or not int(r["full"]):
            continue
        d = read(r)
        z = dict(zip(COUNTS, d["demand"], strict=True))
        assert min(z.values()) >= 0
        assert z["interfaces"] + z["unresolved_faces"] == z["examined_faces"]
        assert z["connected_faces"] <= z["interfaces"] <= z["interface_draws"]
        assert z["short_batches"] <= z["face_batches"]
        assert z["face_fallbacks"] <= z["face_batches"]
        assert 0 <= int(r["coarse05"]) <= 17 - int(r["step"])
        assert d["span"] >= 0
        counts.update(z)
        counts.update(depth=int(r["coarse05"]), span=d["span"])
    result.update({k: counts[k] for k in (*COUNTS, "depth", "span", "fine_calls")})
    return result


analyze = partial(paired.analyze, arms=ARMS, refs=REFS, checker=audit_episode)


def starts(design):
    return {cls(s, t).s.tobytes() for i in range(8) for _, cls, s, t, _ in design(i)}


def first_full(data, keys, out):
    # Compare both sides on the same physical states, before any action differs.
    observations = []
    for key in keys:
        left, right = (data[(*key, arm)] for arm in ARMS)
        for a, b in zip(left, right):
            if a["cut"] or b["cut"]:
                break
            assert a["step"] == b["step"] and a["full"] == b["full"]
            if int(a["full"]):
                for r in (a, b):
                    d = read(r)
                    observations.append(
                        dict(
                            scene=key[0],
                            seed=key[1],
                            task=key[2],
                            step=r["step"],
                            arm=r["arm"],
                            changed=int(a["action"] != b["action"]),
                            calls=r["calls"],
                            face_calls=r["face_calls"],
                            cpu=r["cpu"],
                            graph_ns=d["engine"][0],
                            depth=r["coarse05"],
                            span=d["span"],
                            coarse_goal=r["coarse_goal"],
                            **dict(zip(COUNTS, d["demand"], strict=True)),
                        )
                    )
                break
            assert a["action"] == b["action"]
    write(out / "first_full.csv", observations)
    matched_costs(observations, out)


def matched_costs(rows, out):
    """Ratios over initial full decisions only. Sample intact seed clusters."""
    measures = []
    for scope, seeds in (("primary", SEEDS), ("replication", STRESS)):
        selected = [r for r in rows if r["seed"] in seeds]
        assert len(selected) % 2 == 0
        for name in ("face_calls", "graph_ns", "calls", "cpu", "depth", "span", "coarse_goal"):
            totals = Counter()
            for r in selected:
                totals[r["seed"], r["arm"]] += float(r[name])
            pct, lo, hi = costs.cost_interval([[totals[s, a] for a in ARMS] for s in seeds])
            n = len(selected) // 2
            before, after = [sum(totals[s, a] for s in seeds) / n for a in ARMS]
            measures.append(
                dict(
                    scope=scope,
                    metric=name,
                    n=n,
                    changed=sum(r["changed"] for r in selected) // 2,
                    before=round(before, 8),
                    after=round(after, 8),
                    pct=pct,
                    lo=lo,
                    hi=hi,
                )
            )
    write(out / "matched_costs.csv", measures)


def divergences(data, pairs):
    """Describe the first different action at a common state, before paths diverge."""
    for r in pairs:
        if not r["action_step"]:
            continue
        row = dict(r)
        for arm in ARMS:
            key = r["scene"], r["seed"], r["task"], arm
            trial = data[key][r["action_step"] - 1]
            for field in ("full", "coarse05", "coarse_goal", "measured_goal", "face_calls"):
                row[arm + "_" + field] = trial[field]
            row[arm + "_span"] = read(trial).get("span", "")
        yield row


def audit(data, out, recheck):
    now, prior = starts(cases), starts(previous)
    assert len(now) == 160 and now.isdisjoint(prior)
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    episodes, pairs = analyze(data, keys, out)
    paired.summarize(episodes, pairs, out, SEEDS, STRESS, ARMS, REFS, FIELDS)
    paired.save_traces(data, out, STRESS)
    first_full(data, keys, out)
    affected = interruptions(data)
    if affected:
        groups = trials(recheck.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        analyze(groups, affected, out / "recheck")
    costs.run(
        out,
        arms=ARMS,
        refs=REFS,
        primary=SEEDS,
        stress=STRESS,
        differences=lambda _: divergences(data, pairs),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--recheck", type=Path)
    ap.add_argument("--retry-root", type=Path)
    args = ap.parse_args()
    data = trials(args.primary.glob("*.csv"), COLUMNS)
    folder = args.recheck or args.output / "recheck"
    if args.retry_root:
        for i in range(2):
            retry(args.retry_root, interruptions(data), folder, i, arms=ARMS, rollout=flight)
    audit(data, args.output, folder)

"""Recompute R251 trial outcomes, decisions and paired uncertainty from trace files."""

import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

from benchmarks import flight242_summary as paired
from benchmarks import flight247_summary as historical
from benchmarks import flight248_summary as tab
from benchmarks import flight249_summary as old
from benchmarks import flight250_effects as effects
from benchmarks import flight250_summary as previous
from benchmarks import flight251_checks as checks
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_summary import read
from benchmarks.flight246_summary import starts
from benchmarks.flight248_flips import compare
from benchmarks.flight251 import ARMS, COLUMNS, NAMP, SCOPES, cases, designs, flight
from namp.reserve import choose
from scenarios.flight250 import DriftFlight
from scenarios.flight251 import ChanceFlight

REFS = ("R250L", "R250", "CEM8", "CEM")


def diagnosis(key, rows, outcome):
    c = Counter()
    first = {}
    for i, r in enumerate(rows, 1):
        if r["cut"]:
            break
        d = read(r)
        left = 17 - i
        if int(r["full"]):
            assert int(r["iterations"]) >= 3
            if left >= 2:
                q = d["innovation"]
                assert 0 <= q["split"] <= q["rows"] <= q["branches"] <= 7 * q["rows"]
                assert q["branches"] >= q["rows"] + q["split"]
                c.update(q)
                c["distributed"] += int(q["split"] > 0)
                c["eligible"] += 1
            if d.get("short"):
                assert left <= 6 and int(r["iterations"]) == int(r["coarse_graphs"])
                c["short"] += 1
            z = d.get("discovery")
            c["widened"] += int(bool(z and z["limits"] != z["final"]))
        if not (int(r["screen_hits"]) or int(r["witness_decisions"])):
            first.setdefault("absent", i)
        z = d.get("roll")
        if not z:
            continue
        j = z["chosen"]
        if "extra" in z:
            c["enlarged"] += 1
            c["more"] += z["extra"]
            c["used"] += int(j >= 0 and z["sources"][j] >= 9)
            c["restored"] += int(j >= 0 and min(z["sources"]) >= 9)
        if z["reason"]:
            kind = z["reason"]
            first.setdefault(kind, i)
            first.setdefault("stress", i)
            c[kind] += 1
            c["held"] += int(z["held"])
            c["redirect"] += int(j >= 0 and j != z["ids"][0])
            c["veto"] += int(j < 0)
            if any(min(y) < 1 for y, _ in z["draws"]):
                first.setdefault("fragile", i)
                c["fragile"] += 1
            if z["backup"]:
                c["fallback_checks"] += 1
                plain = choose(z["rows"], z["ids"], z["draws"], None)
                c["fallback_changes"] += int(plain != j)
                c["fallback_routes"] += sum(
                    a != 1 and b == 1
                    for (ys, _), (bs, _) in zip(z["draws"], z["backup"], strict=True)
                    for a, b in zip(ys, bs, strict=True)
                )
    names = "rows split branches eligible distributed short widened enlarged more used restored clearance deadline held redirect veto fragile fallback_checks fallback_changes fallback_routes"
    result = dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        outcome=outcome,
        steps=len(rows),
        **{k: c[k] for k in names.split()},
    )
    for k in ("stress", "clearance", "deadline", "fragile", "absent"):
        result["first_" + k] = first.get(k, "")
        result["lead_" + k] = len(rows) - first[k] if k in first else ""
    return result


def initial(key, seq, pair):
    for a, b in zip(seq["R250L"], seq["R251"]):
        if a["cut"] or b["cut"]:
            break
        assert a["full"] == b["full"]
        if not int(a["full"]):
            paired.same_history(a, b, ("arm",))
            continue
        x, y = [read(v).get("discovery") for v in (a, b)]
        assert bool(x) == bool(y)
        if x:
            shared = set(x) - {"levels", "final"}
            assert set(x) == set(y) and all(x[k] == y[k] for k in shared)
        record = dict(
            scene=key[0],
            seed=key[1],
            task=key[2],
            step=a["step"],
            gain=pair["gain"],
            changed=int(a["action"] != b["action"]),
            feedback=int(a["policy"] != b["policy"]),
            score=int(read(a).get("root_q") != read(b).get("root_q")),
            pool=int(a["digest"] != b["digest"]),
            action_step=pair["action_step"],
        )
        for r in (a, b):
            arm = r["arm"]
            for k in (
                "calls",
                "cpu",
                "face_calls",
                "fine_calls",
                "iterations",
                "coarse_graphs",
                "fine05",
                "coarse05",
                "coarse_goal",
                "witness_decisions",
                "action",
            ):
                record[arm + "_" + k] = r[k]
            record[arm + "_graph_ns"] = read(r)["engine"][0]
            record[arm + "_span"] = read(r)["span"]
        return [record]
    return []


def checked(job):
    key, seq = job
    cls = dict(designs())[key[0]]
    previous.check_scenario(key, cls)
    results = {}
    for a in ARMS:
        options = {}
        if a in ("R250L", "R250"):
            options = dict(guidance=DriftFlight, inspect=previous.inspect)
        elif a == "R251":
            options = dict(guidance=ChanceFlight, inspect=checks.inspect, review=checks)
        results[a] = old.episode(key, cls, a, seq[a], **options)
    pairs = [paired.compare(key, a, "R251", seq, results) for a in REFS]
    first = initial(key, seq, pairs[0])
    flips = []
    if not pairs[0]["cut"] and pairs[0]["gain"]:
        flips.append(
            compare(
                pairs[0], {(*key, a): seq[a] for a in NAMP}, scopes=SCOPES, environments=designs
            )
        )
    stats = diagnosis(key, seq["R251"], results["R251"]["outcome"])
    return list(results.values()), pairs, first, flips, [stats]


def analyze(data, keys, out, workers):
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    jobs = [(k, {a: data[(*k, a)] for a in ARMS}) for k in keys]
    if workers == 1:
        parts = list(map(checked, jobs))
    else:
        with get_context("fork").Pool(workers) as pool:
            parts = pool.map(checked, jobs, chunksize=4)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for i, name in enumerate(("episodes", "pairs", "first_full", "flips", "risk")):
        rows = [r for part in parts for r in part[i]]
        if rows:
            write(out / (name + ".csv"), rows)
        records.append(rows)
    return records


def lead(stats):
    for event in ("success", "post", "limit", "boundary", "fail"):
        group = [
            r
            for r in stats
            if r["outcome"] == event
            or event == "fail"
            and r["outcome"] in ("post", "limit", "boundary")
        ]
        for k in ("stress", "clearance", "deadline", "fragile", "absent"):
            items = [r for r in group if r["first_" + k]]
            yield dict(
                event=event,
                n=len(group),
                signal=k,
                ever=len(items),
                lead2=sum(r["lead_" + k] >= 2 for r in items),
                lead3=sum(r["lead_" + k] >= 3 for r in items),
                before_absent=sum(
                    not r["first_absent"] or r["first_" + k] < r["first_absent"] for r in items
                ),
            )


def audit(data, out, workers, folder, root):
    now = starts(cases)
    assert len(now) == 416 and now.isdisjoint(
        starts(previous.cases)
        | starts(old.cases)
        | starts(old.previous)
        | starts(tab.previous)
        | starts(tab.confirmation)
    )
    keys = sorted((n, s, t) for i in range(8) for n, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 832
    episodes, pairs, first, _, stats = analyze(data, keys, out, workers)
    previous.save_traces(data, out, scopes=SCOPES)
    tab.summarize(
        out,
        episodes,
        pairs,
        data,
        scopes=SCOPES,
        arms=ARMS,
        refs=REFS,
        target="R251",
        namp=NAMP,
        fields=old.FIELDS,
    )
    old.first_table(first, out, scopes=SCOPES, arms=("R250L", "R251"))
    write(out / "alerts.csv", list(lead(stats)))
    signals = list(effects.warnings(out, arms=NAMP))
    write(out / "warnings.csv", signals)
    write(out / "lead.csv", list(effects.warning_summary(signals, arms=NAMP)))
    pooled = []
    for group, scopes in (("persistent_combined", SCOPES[:2]), ("all", SCOPES)):
        seeds = {s for _, ids in scopes for s in ids}
        for a in REFS:
            part = [r for r in pairs if r["reference"] == a and r["seed"] in seeds]
            pooled.append(dict(scope=group, **effects.estimate(part, scopes)))
    write(out / "pooled.csv", pooled)
    affected = interruptions(data)
    if affected:
        if root:
            tab.retry(root, affected, folder, arms=ARMS, environments=designs, rollout=flight)
        groups = trials(folder.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        _, again, _, _, _ = analyze(groups, affected, out / "recheck", 1)
        clean = [r for r in pairs if (r["scene"], r["seed"], r["task"]) not in affected] + again
        write(
            out / "sensitivity.csv",
            [
                historical.differences(
                    name, [r for r in clean if r["seed"] in seeds and r["reference"] == ref]
                )
                for name, seeds in SCOPES
                for ref in REFS
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--recheck", type=Path)
    mode.add_argument("--retry-root", type=Path)
    args = ap.parse_args()
    audit(
        trials(args.folder.glob("*.csv"), COLUMNS),
        args.output,
        args.workers,
        args.recheck or args.output / "recheck",
        args.retry_root,
    )

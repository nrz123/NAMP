"""Report signed coarse successors, on-policy disputes and CPU tails."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight250_effects import read
from benchmarks.flight258 import ARMS, NAMP, SCOPES
from benchmarks.flight258_caps import CAPS


def key(r):
    return r["scene"], int(r["seed"]), r["task"]


def budget(folder):
    time = defaultdict(Counter)
    for path in (folder / "caps").glob("stream*.csv"):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                a, cap = r["arm"].split("_")
                z = time[cap, a]
                data = json.loads(r["audit"]) if r["audit"] and not r["cut"] else {}
                corr = data.get("corridor", {})
                z.update(
                    decisions=1,
                    first_cut=int(bool(r["cut"]) and r["step"] == "1"),
                    cuts=int(bool(r["cut"])),
                    eligible=int(bool(corr)),
                    enabled=int(bool(corr.get("enabled"))),
                    extended=int(bool(corr.get("paths"))),
                    checked=len(corr.get("checks", [])),
                    disputes=int(bool(data.get("forecast", {}).get("dispute"))),
                    deep=int(int(r["coarse05"] or 0) >= 3),
                    alert_additions=int(
                        bool(data.get("forecast", {}).get("early", {}).get("checks"))
                    ),
                )
    for cap in CAPS:
        for a in ARMS:
            yield dict(budget=cap, arm=a, **time[cap, a])


def timing(folder, serial):
    # The first endpoint holds the controller fixed. The second runs the
    # actual budget-aware policy, so the two must not be pooled.
    from benchmarks.flight250_effects import estimate

    for source, scopes, data in (
        ("observed", SCOPES, read(folder, "episodes")),
        (
            "enforced",
            [(n, ids[:2]) for n, ids in SCOPES],
            read(folder / "caps", "episodes") if serial else [],
        ),
    ):
        if not data:
            continue
        rows = defaultdict(dict)
        for r in data:
            if source == "enforced" and r["budget"] != "cpu":
                continue
            late = float(r["max_cpu"]) > 0.15 if source == "observed" else r["outcome"] == "cpu"
            rows[key(r)][r["arm"]] = int(late)
        for ref in NAMP[:-1]:
            paired = [
                dict(
                    seed=k[1],
                    reference=ref,
                    comparison="R258",
                    gain=v[ref] - v["R258"],
                    cut=0,
                    action_step=0,
                )
                for k, v in rows.items()
            ]
            test = estimate(paired, scopes)
            yield dict(
                protocol=source,
                reference=ref,
                n=len(paired),
                before=sum(v[ref] for v in rows.values()),
                after=sum(v["R258"] for v in rows.values()),
                avoided=test["gained"],
                new=test["lost"],
                reduction_pp=test["pp"],
                lo=test["lo"],
                hi=test["hi"],
                sign_p=test["sign_p"],
            )


def reach(folder):
    cases = {key(r): r for r in read(folder, "first")}
    pairs = [
        r
        for r in read(folder, "pairs")
        if r["reference"] == "Pace" and r["comparison"] == "Trust"
    ]
    assert len(pairs) == 960
    for name in (
        "all",
        "extended",
        "probes",
        "changed_law",
        "direction",
        "same_direction",
        "first_action",
        "later",
    ):
        items = []
        for r in pairs:
            f = cases.get(key(r))
            if not f:
                assert not int(r["action_step"])
                continue
            if (
                name == "all"
                or name in {"extended", "probes", "changed_law"}
                and int(f[name])
                or name == "direction"
                and int(f["direction"])
                or name == "same_direction"
                and not int(f["direction"])
                or name == "first_action"
                and int(f["segment_action"])
                or name == "later"
                and int(r["action_step"]) > int(f["step"])
            ):
                items.append((r, f))
        yield dict(
            group=name,
            n=len(items),
            changed=sum(int(r["action_step"]) > 0 for r, f in items),
            gained=sum(int(r["gain"]) > 0 for r, f in items),
            lost=sum(int(r["gain"]) < 0 for r, f in items),
            **{
                a + "_" + k: sum(float(f[a + "_" + k]) >= threshold for r, f in items)
                for a in ("Pace", "Trust")
                for k, threshold in (("depth", 3), ("span", 2))
            },
            **{
                k: sum(int(f[k]) for r, f in items)
                for k in ("plain_hit", "new_hit", "segment_action")
            },
        )


def switches(folder):
    pairs = {
        key(r): r
        for r in read(folder, "pairs")
        if r["reference"] == "Trust" and r["comparison"] == "R258"
    }
    assert len(pairs) == 960
    logs = defaultdict(dict)
    for path in sorted((folder / "traces").glob("R258_*.csv")):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                if not r["cut"]:
                    logs[key(r)][int(r["step"])] = json.loads(r["audit"] or "{}")
    assert set(pairs) == set(logs)
    for k, row in sorted(pairs.items()):
        steps = logs[k]
        i = int(row["action_step"])
        pivot = steps[i].get("forecast", {}).get("dispute") if i else None
        stage = (
            "unchanged"
            if not i
            else "history"
            if not pivot
            else ("veto" if pivot["veto"] else "signed_hold" if pivot["kept"] else "challenger")
        )
        forecasts = [z["forecast"] for z in steps.values() if "forecast" in z]
        checks = [c for z in steps.values() for c in z.get("corridor", {}).get("checks", [])]
        disputes = [z["dispute"] for z in forecasts if "dispute" in z]
        yield dict(
            scene=k[0],
            seed=k[1],
            task=k[2],
            stage=stage,
            first=i,
            gain=int(row["gain"]),
            signed_branches=2 * len(checks),
            different_cell=sum(not d[0] and not d[2] for c in checks for d in c[-1]),
            stopped=sum(bool(d[0]) for c in checks for d in c[-1]),
            matches=sum(d[2] for c in checks for d in c[-1]),
            segment_calls=sum(c[3] for c in checks),
            disputes=len(disputes),
            kept=sum(bool(z["kept"]) for z in disputes),
            vetoes=sum(bool(z["veto"]) for z in disputes),
            pressure_calls=sum(z["pressure"]["calls"] for z in forecasts if "dispute" in z),
            plan_additions=sum(bool(z["early"]["checks"]) for z in forecasts),
            adopted=sum(z["selected"] >= z["early"]["before"] for z in forecasts),
            no_hit=int(any(not z["hits"] for z in forecasts)),
        )


def stages(rows):
    for group in ("all", "unchanged", "veto", "signed_hold", "challenger", "history"):
        sub = rows if group == "all" else [r for r in rows if r["stage"] == group]
        yield dict(
            stage=group,
            n=len(sub),
            gained=sum(r["gain"] == 1 for r in sub),
            lost=sum(r["gain"] == -1 for r in sub),
            **{k: sum(r[k] for r in sub) for k in list(rows[0])[6:]},
        )


def run(folder, out, serial):
    out.mkdir(exist_ok=True, parents=True)
    records = list(switches(folder))
    write(out / "switches.csv", records)
    write(out / "interventions.csv", list(stages(records)))
    write(out / "reach.csv", list(reach(folder)))
    write(out / "timing.csv", list(timing(folder, serial)))
    if serial:
        write(out / "caps" / "access_detail.csv", list(budget(folder)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()
    run(args.folder, args.out, args.serial)

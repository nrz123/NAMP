"""Audit next-decision risk on the non-intervening arm and the paired outcomes."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight250_effects import read
from benchmarks.flight257 import ARMS, NAMP, SCOPES
from benchmarks.flight257_caps import CAPS


def key(r):
    return r["scene"], int(r["seed"]), r["task"]


def tapes(folder):
    events = defaultdict(dict)
    for arm in NAMP:
        for path in (folder / "traces").glob(arm + "_*.csv"):
            with path.open(newline="") as fp:
                for r in csv.DictReader(fp):
                    assert r["arm"] == arm
                    z = (
                        json.loads(r["audit"]).get("forecast")
                        if r["audit"] and not r["cut"]
                        else None
                    )
                    if z:
                        events[(*key(r), arm)][int(r["step"])] = z
    return events


def prediction(entries):
    # Span runs the same detector without adaptive addition of candidates.
    # Restrict to windows with a recorded forecast on both adjacent steps.
    seen = positives = hits = misses = 0
    for i, z in sorted(entries.items()):
        if not z["hits"]:
            break
        if i + 1 not in entries:
            continue
        seen += 1
        flag = z["early"]["reason"] in ("gap", "deadline")
        empty = not entries[i + 1]["hits"]
        positives += int(flag)
        hits += int(flag and empty)
        misses += int(not flag and empty)
    return dict(pairs=seen, alarms=positives, tp=hits, fn=misses)


def forecasts(folder):
    events = tapes(folder)
    first = {key(r): r for r in read(folder, "first")}
    comparisons = {
        key(r): r
        for r in read(folder, "pairs")
        if r["reference"] == "Span" and r["comparison"] == "R257"
    }
    assert len(comparisons) == 960
    for k, r in sorted(comparisons.items()):
        span = events[(*k, "Span")]
        seq = events[(*k, "R257")]
        prev = events[(*k, "R256")]
        stage = "unchanged"
        if int(r["action_step"]):
            i = int(r["action_step"])
            stage = seq.get(i, {}).get("early", {}).get("reason", "other")
        x = {
            k1: sum(1 for z in seq.values() if z["early"]["reason"] == k1)
            for k1 in ("gap", "deadline", "empty")
        }

        def applied(z):
            return z["early"]["checks"] > 0

        def used(z):
            return z["selected"] >= z["early"]["before"]

        advance = [z for z in seq.values() if z["early"]["reason"] in ("gap", "deadline")]
        late = [z for z in seq.values() if z["early"]["reason"] == "empty"]
        assert not any(z["early"].get("skip") for z in seq.values())
        assert not any(z["early"]["checks"] for z in span.values())
        yield dict(
            scene=k[0],
            seed=k[1],
            task=k[2],
            first=int(k in first),
            stage=stage,
            **prediction(span),
            **x,
            gain=int(r["gain"]),
            first_difference=int(r["action_step"]),
            proactive=sum(map(applied, advance)),
            adopted=sum(map(used, advance)),
            reactive=sum(map(applied, late)),
            repaired=sum(map(used, late)),
            added_calls=sum(z["early"]["calls"] for z in seq.values()),
            proactive_calls=sum(z["early"]["calls"] for z in advance),
            **{
                name + "_miss": int(any(not z["hits"] for z in stream.values()))
                for name, stream in (("R256", prev), ("Span", span), ("R257", seq))
            },
            **{
                name + "_checks": len(stream)
                for name, stream in (("R256", prev), ("Span", span), ("R257", seq))
            },
        )


def bands(rows):
    # Resample entire seeds within scene strata including those without a usable pair.
    groups = defaultdict(Counter)
    fields = ("pairs", "alarms", "tp", "fn", "R256_miss", "Span_miss", "R257_miss")
    for row in rows:
        groups[row["seed"]].update({k: row[k] for k in fields})
    rng = np.random.default_rng(257)
    draws = np.zeros((20000, len(fields)))
    raw = np.zeros(len(fields))
    for _, ids in SCOPES:
        matrix = np.array([[groups[s][k] for k in fields] for s in ids])
        draws += rng.multinomial(len(ids), [1 / len(ids)] * len(ids), len(draws)) @ matrix
        raw += matrix.sum(axis=0)
    n, w, t, f, old, control, new = np.vstack([raw, draws]).T
    for metric, result in (
        ("alert_rate", w / n),
        ("precision", t / w),
        ("no_alert_risk", f / (n - w)),
        ("recall", t / (t + f)),
        ("risk_ratio", (t / w) / (f / (n - w))),
        ("empty_delta_vs_R256", (new - old) / len(rows)),
        ("empty_delta_vs_Span", (new - control) / len(rows)),
    ):
        lo, hi = np.quantile(result[1:], [0.025, 0.975])
        yield dict(metric=metric, estimate=result[0], lo=lo, hi=hi)


def groups(rows):
    for stage in ("all", "unchanged", "gap", "deadline", "empty", "clear", "other"):
        subset = rows if stage == "all" else [r for r in rows if r["stage"] == stage]
        yield dict(
            stage=stage,
            n=len(subset),
            gained=sum(r["gain"] > 0 for r in subset),
            lost=sum(r["gain"] < 0 for r in subset),
            **{
                k: sum(r[k] for r in subset)
                for k in list(rows[0])[5:]
                if k not in ("gain", "first_difference")
            },
        )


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
                    comparison="R257",
                    gain=v[ref] - v["R257"],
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
                after=sum(v["R257"] for v in rows.values()),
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
        if r["reference"] == "Lean" and r["comparison"] == "Span"
    ]
    assert len(pairs) == 960
    for name in ("all", "extended", "direction", "same_direction", "first_action", "later"):
        items = []
        for r in pairs:
            f = cases.get(key(r))
            if not f:
                assert not int(r["action_step"])
                continue
            if (
                name == "all"
                or name == "extended"
                and int(f["extended"])
                or name == "direction"
                and int(f["direction"])
                or name == "same_direction"
                and not int(f["direction"])
                or name == "first_action"
                and int(f["long_action"])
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
                for a in ("Lean", "Span")
                for k, threshold in (("depth", 3), ("span", 2))
            },
            **{
                k: sum(int(f[k]) for r, f in items)
                for k in ("plain_hit", "new_hit", "long_action")
            },
        )


def run(folder, out, serial):
    out.mkdir(exist_ok=True, parents=True)
    records = list(forecasts(folder))
    write(out / "prediction.csv", records)
    write(out / "warning.csv", list(bands(records)))
    write(out / "interventions.csv", list(groups(records)))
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

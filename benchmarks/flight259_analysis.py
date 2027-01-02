"""Explain the matched first decision and check serial resource replays."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read as read_step
from benchmarks.flight242_summary import same_history
from benchmarks.flight250_effects import estimate, read
from benchmarks.flight259 import ARMS, COLUMNS, NAMP, SCOPES
from benchmarks.flight259_audit import EXTRA
from benchmarks.flight259_caps import CAPS, N


def first_effects(first, ref, arm="R259"):
    # Reweight the denominator with the same bootstrap draws. Not every seed
    # requires full search on each task. Keep zero-count seeds in the draws.
    rng = np.random.default_rng(258)
    labels = [s for _, ids in SCOPES for s in ids]
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in SCOPES]
    )
    counts = Counter(int(r["seed"]) for r in first)
    divisor = weights @ np.array([counts[s] for s in labels])
    for m in ("cpu", "late", "calls", "graph_ms", "depth", "span", "goal", "metre"):
        values = []
        for a in (ref, arm):
            key = a + "_" + ("span" if m == "metre" else m)
            arr = np.array([float(r[key]) for r in first])
            if m == "metre":
                arr = (arr >= 1).astype(float)
            if m == "cpu":
                arr *= 1000
            values.append(arr)
        groups = Counter()
        for r, v in zip(first, values[1] - values[0], strict=True):
            groups[int(r["seed"])] += v
        draws = (weights @ np.array([groups[s] for s in labels])) / divisor
        lo, hi = np.quantile(draws, [0.025, 0.975])
        yield dict(
            metric="cpu_ms" if m == "cpu" else m,
            n=len(first),
            reference=ref,
            before=values[0].mean(),
            comparison=arm,
            after=values[1].mean(),
            difference=(values[1] - values[0]).mean(),
            lo=lo,
            hi=hi,
            **{
                a + "_p95": np.quantile(v, 0.95)
                for a, v in zip(("before", "after"), values, strict=True)
            },
        )


def review_mode(r):
    d = read_step(r)
    log = d.get("successor", {})
    if log.get("backup") in ("cpu", "calls"):
        return log["backup"]
    return log.get("mode", d.get("stress_pair", {}).get("reason"))


def serial(folder, out):
    normal = trials((folder / "traces").glob("*.csv"), COLUMNS)
    limited = trials((folder / "caps").glob("stream*.csv"), COLUMNS)
    df = read(out / "caps", "episodes")
    strata = [(s, ids[:2]) for s, ids in SCOPES]
    results = []
    for b in CAPS:
        records = {
            (r["scene"], int(r["seed"]), r["task"], r["arm"]): r["outcome"]
            for r in df
            if r["budget"] == b
        }
        assert len(records) == N * len(ARMS)
        for ref in ARMS:
            if ref == "R259":
                continue
            pairs = []
            for (scene, s, t, a), old in records.items():
                if a != ref:
                    continue
                new = records[scene, s, t, "R259"]
                change = 0
                x, y = [limited[scene, s, t, k + "_" + b] for k in (ref, "R259")]
                for i, (before, r) in enumerate(zip(x, y), 1):
                    if before["cut"] or r["cut"]:
                        break
                    if before["action"] != r["action"]:
                        change = i
                        break
                pairs.append(
                    dict(
                        seed=s,
                        reference=ref,
                        comparison="R259",
                        gain=int(new == "success") - int(old == "success"),
                        cut=int(old in ("cpu", "calls") or new in ("cpu", "calls")),
                        action_step=change,
                    )
                )
            results.append(dict(budget=b, **estimate(pairs, strata)))
    write(out / "caps" / "pairs.csv", results)
    records = []
    for (scene, s, t, label), seq in sorted(limited.items()):
        a, b = label.split("_")
        if b != "default":
            continue
        base = normal[scene, s, t, a]
        # A CPU cut leaves no action. Compare the entire common executed
        # prefix and report both interruption steps rather than dropping it.
        main_cut, serial_cut = base[-1]["cut"], seq[-1]["cut"]
        checked = 0
        for r, z in zip(base, seq):
            if r["cut"] or z["cut"]:
                break
            same_history(r, z, ("arm",))
            checked += 1
        assert checked == min(len(base) - bool(main_cut), len(seq) - bool(serial_cut))
        assert main_cut or serial_cut or checked == len(base) == len(seq)
        records.append(
            dict(
                scene=scene,
                seed=s,
                task=t,
                arm=a,
                main_cpu=sum(float(r["cpu"]) for r in base),
                serial_cpu=sum(float(r["cpu"]) for r in seq),
                steps=len(seq),
                primary_steps=len(base),
                paired_steps=checked,
                primary_cut=main_cut,
                serial_cut=serial_cut,
                calls=sum(int(r["calls"]) for r in seq),
            )
        )
    assert len(records) == N * len(ARMS)
    write(out / "caps" / "recheck.csv", records)
    groups = []
    for label in CAPS:
        for arm in NAMP:
            seqs = [seq for (*_, k), seq in limited.items() if k == arm + "_" + label]
            assert len(seqs) == N
            attempts = [r for seq in seqs for r in seq if not r["cut"] and r["full"] == "1"]
            screens = [r for r in attempts if "discovery" in read_step(r)]
            groups.append(
                dict(
                    budget=label,
                    arm=arm,
                    full=len(attempts),
                    empty=sum(int(r["coarse_graphs"]) == 0 for r in attempts),
                    initial=len(screens),
                    expanded=sum(int(r["coarse_graphs"]) > 0 for r in screens),
                    tested=sum(
                        read_step(r).get("advance", {}).get("mode") == "tested" for r in screens
                    ),
                    risk=sum(review_mode(r) == "tested" for r in screens),
                    skipped=sum(review_mode(r) in ("calls", "cpu") for r in screens),
                    total_calls=sum(int(r["calls"]) for seq in seqs for r in seq),
                    total_cpu=sum(float(r["cpu"]) for seq in seqs for r in seq),
                )
            )
    write(out / "caps" / "access.csv", groups)


def safety(folder):
    pairs = read(folder, "pairs")
    for a, b in [(v, "R259") for v in ARMS if v != "R259"] + EXTRA:
        group = [r for r in pairs if r["reference"] == a and r["comparison"] == b]
        for event in ("post", "boundary", "limit"):
            # A positive change is a reduction. A switch from post to limit is
            # included in avoided collisions, and excluded from saved flights.
            rows = [
                dict(r, gain=int(r["before"] == event) - int(r["after"] == event))
                for r in group
            ]
            stats = estimate(rows, SCOPES)
            yield dict(
                event=event,
                **stats,
                rescued=sum(r["before"] == event and r["after"] == "success" for r in rows),
                lost_success=sum(
                    r["after"] == event and r["before"] == "success" for r in rows
                ),
            )


def expenses(folder):
    for arm in NAMP:
        c = Counter()
        for path in sorted((folder / "traces").glob(arm + "_*.csv")):
            with path.open(newline="") as fp:
                for r in csv.DictReader(fp):
                    x = json.loads(r["audit"] or "{}")
                    f = x.get("forecast", {})
                    p = f.get("pressure") or {}
                    rescue = f.get("rescue", [0, 0, 0])
                    for k in (
                        "calls",
                        "screen_calls",
                        "repair_calls",
                        "face_calls",
                        "fine_calls",
                        "review_calls",
                        "continuous_calls",
                    ):
                        c[k] += int(r[k])
                    c.update(
                        checks=int(bool(f)),
                        keep=int(bool(f.get("keep"))),
                        pressure=int(bool(p)),
                        pressure_calls=p.get("calls", 0),
                        bound=int(f.get("skip_pressure") == "bound"),
                        solo=int(f.get("skip_pressure") == "solo"),
                        rescue=int(bool(rescue[0])),
                        rescue_calls=rescue[1],
                        rescue_found=int(rescue[2] > 0),
                        rescue_adopted=int(
                            bool(rescue[0]) and f["selected"] >= f["checks"] - rescue[0]
                        ),
                        choices=f.get("checks", 0),
                        forecast_calls=f.get("calls", 0),
                    )
        assert c["calls"] == 57 * 960 + sum(
            c[k]
            for k in (
                "screen_calls",
                "repair_calls",
                "face_calls",
                "fine_calls",
                "review_calls",
                "continuous_calls",
            )
        )
        yield dict(arm=arm, **c)


def layers(folder):
    first = read(folder, "first")
    pairs = read(folder, "pairs")
    ix = {(r["scene"], r["seed"], r["task"]): r for r in first}
    for ref, comparison in [
        ("R256", "R259"),
        ("R258", "R259"),
        ("Pace", "R259"),
        ("Pace", "Route"),
        ("Route", "R259"),
    ]:
        changes = []
        for pair in pairs:
            if (pair["reference"], pair["comparison"]) != (ref, comparison):
                continue
            key = tuple(pair[k] for k in ("scene", "seed", "task"))
            i = int(pair["action_step"])
            if not i:
                continue
            r = ix[key]
            assert i >= int(r["step"])
            changes.append((pair, r, "initial" if int(r["step"]) == i else "later"))
        for when in ("initial", "later", "different_turn", "root_rescored"):
            group = [
                pair
                for pair, r, t in changes
                if when == t
                or (when == "different_turn" and int(r["direction"]))
                or (when == "root_rescored" and int(r["lead_changed"]))
            ]
            yield dict(
                reference=ref,
                comparison=comparison,
                when=when,
                changed=len(group),
                gained=sum(r["gain"] == "1" for r in group),
                lost=sum(r["gain"] == "-1" for r in group),
            )


def flips(folder):
    """Report each trajectory that changed the primary success endpoint."""
    data = trials((folder / "traces").glob("R25[69]_*.csv"), COLUMNS)
    for r in read(folder, "pairs"):
        if (r["reference"], r["comparison"]) != ("R256", "R259") or not int(r["gain"]):
            continue
        key = (r["scene"], int(r["seed"]), r["task"])
        info = {
            k: r[k] for k in ("scene", "seed", "task", "before", "after", "gain", "action_step")
        }
        i = int(r["action_step"]) - 1
        assert i >= 0
        for arm in ("R256", "R259"):
            seq = data[(*key, arm)]
            assert not seq[-1]["cut"]
            info[arm + "_first_diff_full"] = seq[i]["full"]
            info[arm + "_full_after"] = sum(int(z["full"]) for z in seq[i + 1 :])
            info[arm + "_end_step"] = seq[-1]["step"]
            info[arm + "_end_distance"] = seq[-1]["distance"]
        yield info


def run(folder, out, limited):
    first = read(folder, "first")
    out.mkdir(exist_ok=True, parents=True)
    write(
        out / "first_effects.csv",
        [r for ref in NAMP[:-1] for r in first_effects(first, ref)]
        + list(first_effects(first, "Pace", "Route")),
    )
    write(out / "collision.csv", list(safety(folder)))
    write(out / "allocation.csv", list(expenses(folder)))
    write(out / "changes.csv", list(layers(folder)))
    write(out / "flips.csv", list(flips(folder)))
    if limited:
        serial(folder, out)
        extra = []
        for path in sorted((folder / "caps").glob("stream*.csv")):
            with path.open(newline="") as fp:
                for r in csv.DictReader(fp):
                    if r["arm"].endswith("_cpu"):
                        extra.append(r)
        write(
            out / "caps" / "stress.csv",
            [
                dict(
                    arm=a,
                    steps=len(rows),
                    first_cut=sum(r["step"] == "1" and r["cut"] == "cpu" for r in rows),
                    deep=sum(int(r["coarse05"] or 0) >= 3 for r in rows),
                    conditional=sum(
                        len(json.loads(r["audit"] or "{}").get("route", {}).get("prefix", []))
                        for r in rows
                    ),
                )
                for a in ARMS
                for rows in [[r for r in extra if r["arm"] == a + "_cpu"]]
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limits", action="store_true")
    args = ap.parse_args()
    run(args.folder, args.out, args.limits)

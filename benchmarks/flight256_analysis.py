"""Explain the matched first decision and check serial resource replays."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read as read_step
from benchmarks.flight242_summary import same_history
from benchmarks.flight250_effects import estimate, read
from benchmarks.flight256 import ARMS, COLUMNS, NAMP, SCOPES
from benchmarks.flight256_caps import CAPS, N


def summary(first):
    for ref in NAMP[:-1]:
        for label, rows in (
            ("all", first),
            ("tested", [r for r in first if r["reason"] == "tested"]),
            ("compared", [r for r in first if r["backup"] == "compared"]),
            ("immediate", [r for r in first if int(r[ref + "_changed"])]),
            ("later", [r for r in first if int(r[ref + "_diff"]) > int(r["step"])]),
            ("identical", [r for r in first if not int(r[ref + "_diff"])]),
        ):

            def total(k):
                return sum(int(r[k] or 0) for r in rows)

            yield dict(
                reference=ref,
                scope=label,
                n=len(rows),
                **{
                    k: total(k)
                    for k in (
                        "stress_calls",
                        "extra",
                        "reranked",
                        "old_switch",
                        "held_switch",
                        "failures",
                        "recovered",
                        "reversed",
                        "steered",
                        "extra_used",
                        "direct",
                    )
                },
                **{
                    k: sum(r["reason"] == k for r in rows)
                    for k in ("tested", "absent", "unopposed", "margin", "terminal")
                },
                changed=total(ref + "_changed"),
                gained=sum(int(r[ref + "_gain"]) > 0 for r in rows),
                lost=sum(int(r[ref + "_gain"]) < 0 for r in rows),
            )


def first_effects(first, ref):
    # Reweight the denominator with the same bootstrap draws. Not every seed
    # requires full search on each task. Keep zero-count seeds in the draws.
    rng = np.random.default_rng(256)
    labels = [s for _, ids in SCOPES for s in ids]
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in SCOPES]
    )
    counts = Counter(int(r["seed"]) for r in first)
    divisor = weights @ np.array([counts[s] for s in labels])
    for m in ("cpu", "late", "calls", "graph_ms", "depth", "span", "goal", "metre"):
        values = []
        for a in (ref, "R256"):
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
            R256=values[1].mean(),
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
            if ref == "R256":
                continue
            pairs = []
            for (scene, s, t, a), old in records.items():
                if a != ref:
                    continue
                new = records[scene, s, t, "R256"]
                change = 0
                x, y = [limited[scene, s, t, k + "_" + b] for k in (ref, "R256")]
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
                        comparison="R256",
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
        assert len(base) == len(seq)
        for r, z in zip(base, seq, strict=True):
            same_history(r, z, ("arm",))
        records.append(
            dict(
                scene=scene,
                seed=s,
                task=t,
                arm=a,
                main_cpu=sum(float(r["cpu"]) for r in base),
                serial_cpu=sum(float(r["cpu"]) for r in seq),
                steps=len(seq),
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    first = read(args.folder, "first")
    write(args.out / "decisions.csv", list(summary(first)))
    write(
        args.out / "first_effects.csv",
        [r for ref in NAMP[:-1] for r in first_effects(first, ref)],
    )
    if args.serial:
        serial(args.folder, args.out)

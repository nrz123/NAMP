"""Explain the matched first decision and check serial resource replays."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight242_summary import same_history
from benchmarks.flight250_effects import estimate, read
from benchmarks.flight253 import ARMS, COLUMNS, NAMP, SCOPES
from benchmarks.flight253_caps import CAPS, N


def summary(first):
    eligible = [r for r in first if int(r["ready"])]
    for name, rows in (
        ("all", first),
        ("ready", eligible),
        ("single", [r for r in eligible if int(r["distinct"]) == 1]),
        ("choice", [r for r in eligible if int(r["distinct"]) > 1]),
        ("other", [r for r in first if not int(r["ready"])]),
        ("immediate", [r for r in first if int(r["changed"])]),
        ("later", [r for r in first if int(r["diff_step"]) > int(r["step"])]),
        ("identical", [r for r in first if not int(r["diff_step"])]),
    ):
        yield dict(
            group=name,
            n=len(rows),
            proposed=sum(int(r["options"]) > 0 for r in rows),
            **{
                k: sum(int(r[k]) for r in rows)
                for k in ("access", "ready", "valued", "rerank", "direct", "changed")
            },
            longer=sum(float(r["R253_span"]) > float(r["R252_span"]) for r in rows),
            gained=sum(int(r["gain"]) > 0 for r in rows),
            lost=sum(int(r["gain"]) < 0 for r in rows),
        )


def first_effects(first):
    # Reweight the denominator with the same bootstrap draws. Not every seed
    # requires full search on each task. Keep zero-count seeds in the draws.
    rng = np.random.default_rng(253)
    labels = [s for _, ids in SCOPES for s in ids]
    weights = np.hstack(
        [rng.multinomial(len(ids), [1 / len(ids)] * len(ids), 20000) for _, ids in SCOPES]
    )
    counts = Counter(int(r["seed"]) for r in first)
    divisor = weights @ np.array([counts[s] for s in labels])
    for m in ("cpu", "late", "calls", "graph_ms", "depth", "span", "goal", "metre"):
        values = []
        for a in NAMP:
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
            R252=values[0].mean(),
            R253=values[1].mean(),
            difference=(values[1] - values[0]).mean(),
            lo=lo,
            hi=hi,
            **{a + "_p95": np.quantile(v, 0.95) for a, v in zip(NAMP, values, strict=True)},
        )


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
            if ref == "R253":
                continue
            pairs = []
            for (scene, s, t, a), old in records.items():
                if a != ref:
                    continue
                new = records[scene, s, t, "R253"]
                change = 0
                x, y = [limited[scene, s, t, k + "_" + b] for k in (ref, "R253")]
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
                        comparison="R253",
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--serial", action="store_true")
    args = ap.parse_args()
    first = read(args.out, "first")
    write(args.out / "decisions.csv", list(summary(first)))
    write(args.out / "first_effects.csv", list(first_effects(first)))
    if args.serial:
        serial(args.folder, args.out)

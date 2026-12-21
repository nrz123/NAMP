"""Rebuild or verify R199 from paired raw archives, including training restarts."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from benchmarks import flight198_feedback as feedback198
from benchmarks.flight197 import table
from benchmarks.flight198 import paired
from benchmarks.flight199_cases import case
from experiments.flight199 import DISTANCES, MODES, ROOT, STREAMS, TEST, TRAIN, read, source
from experiments.flight199_run import ARMS, POST, PRE
from namp.training import _digest


def feedback(root):
    # Reuse R198's exact pair, wind, budget, tree and gradient-count checks.
    with patch.multiple(
        feedback198, source=source, TRAIN=TRAIN, TEST=TEST, MODES=MODES, boot=lambda runs: ()
    ):
        data = feedback198.feedback(root)
    del data["sampling_intervals"]
    return data


def summaries(rows):
    for distance in (*DISTANCES, "all"):
        for arm in ARMS:
            seq = [r for r in rows if r["arm"] == arm and distance in ("all", r["distance"])]
            n = len(seq)
            assert n == len(TEST) * (3 if distance == "all" else 1)

            def total(m):
                return sum(r[m] for r in seq)

            steps = total("steps")
            yield dict(
                distance=distance,
                arm=arm,
                n=n,
                **{
                    m: total(m)
                    for m in (
                        "success",
                        "unsafe",
                        "steps",
                        "passes",
                        "root_fail",
                        "root_goal",
                        "fine_fail",
                        "action_changed",
                        "first_direction_changed",
                        "fine",
                        "coarse",
                        "moved",
                        "extra",
                        "strict",
                        "strict_case",
                        "within",
                        "within_case",
                        "nominal_goal",
                        "wind_goal",
                        "both_goal",
                        "exact_goal",
                        "caused",
                        "initial_fine",
                        "initial_coarse",
                        "initial_moved",
                        "initial_extra",
                        "initial_strict",
                        "initial_exact",
                        "initial_centers",
                        "first_1_fail",
                        "first_2_fail",
                        "first_3_fail",
                    )
                },
                timeout=n - total("success") - total("unsafe"),
                calls=total("calls") / steps,
                cpu_ms=1000 * total("cpu") / steps,
                calls_case=total("calls") / n,
                cpu_case=total("cpu") / n,
                max_calls=max(r["max_calls"] for r in seq),
                max_cpu=max(r["max_cpu"] for r in seq),
            )


def horizons(rows):
    for distance in (*DISTANCES, "all"):
        for arm in ARMS:
            seq = [r for r in rows if r["arm"] == arm and distance in ("all", r["distance"])]
            for when in ("first", "last"):
                for j in (0, 1, 2, 3, "best"):
                    p = f"{when}_{j}_"

                    def values(metric):
                        return [r[p + metric] for r in seq]

                    yield dict(
                        distance=distance,
                        arm=arm,
                        iteration=when,
                        level=j,
                        n=len(seq),
                        **{
                            m: sum(values(m)) if j != "best" else ""
                            for m in ("fail", "positive", "borrowed", "conflict")
                        },
                        **{m: mean(values(m)) for m in ("depth", "nominal", "wind")},
                        **{
                            m + "_beyond": sum(
                                a > r[f"{when}_0_{m}"] for a, r in zip(values(m), seq)
                            )
                            for m in ("depth", "nominal", "wind")
                        },
                    )


def labels(rows):
    for distance in (*DISTANCES, "all"):
        for scale in (1, 2, 3):
            for mode in (*MODES, "loo"):
                seq = [
                    r
                    for r in rows
                    if r["mode"] == mode
                    and r["scale"] == scale
                    and distance in ("all", r["distance"])
                ]
                z = {
                    k: sum(r[k] for r in seq)
                    for k in seq[0]
                    if k not in ("seed", "mode", "scale", "distance")
                }
                yield dict(distance=distance, scale=scale, mode=mode, **z)


def contrasts(rows):
    # Match entire seeds, never treat three distances as independent replicates.
    rng = np.random.default_rng(199)
    indices = rng.integers(len(TEST), size=(20000, len(TEST)))
    pairs = [(a, "center") for a in PRE[1:]] + [(a, POST[0]) for a in POST[1:]]
    pairs.extend(zip(POST, MODES, strict=True))
    pairs.extend(
        [
            ("empirical", "box"),
            ("box_neg", "root_neg"),
            ("trained_empirical", "trained_box"),
            ("empirical", "empirical_neg"),
            ("box", "box_neg"),
        ]
    )
    metrics = (
        "success",
        "unsafe",
        "strict_case",
        "within_case",
        "initial_moved",
        "first_3_fail",
        "first_3_nominal",
        "first_3_wind",
        "first_best_nominal",
        "first_best_wind",
        "last_3_nominal",
        "last_3_wind",
        "last_best_nominal",
        "last_best_wind",
        "calls",
        "cpu",
    )
    for d in (*DISTANCES, "all"):
        seq = {
            a: [r for r in rows if r["arm"] == a and d in ("all", r["distance"])] for a in ARMS
        }
        for a, b in pairs:
            left, right = seq[a], seq[b]
            keys = [(r["seed"], r["distance"]) for r in left]
            assert keys == [(r["seed"], r["distance"]) for r in right] and keys == sorted(keys)
            for m in metrics:
                x, y = ([r[m] for r in s] for s in (left, right))
                info = paired(x, y) if m in metrics[:6] else None
                diffs = np.subtract(x, y).reshape(len(TEST), -1).mean(axis=1)
                lo, hi = np.quantile(diffs[indices].mean(axis=1), [0.025, 0.975])
                yield dict(
                    distance=d,
                    arm=a,
                    reference=b,
                    metric=m,
                    left=mean(x),
                    right=mean(y),
                    delta=diffs.mean(),
                    lo=lo,
                    hi=hi,
                    win=info["win"] if info else "",
                    loss=info["loss"] if info else "",
                    p=info["p"] if info and d != "all" else "",
                )


def collect(root, folder, workers):
    out = feedback(root)
    digests = {}
    for g in STREAMS:
        parent = _digest(read(source(g)))
        for arm in ARMS:
            digests[g, arm] = (
                parent if arm in PRE else _digest(read(root / arm[8:] / g / "learned.json.gz"))
            )
    rows, goals, observations, changes = [], [], [], []
    with get_context("fork").Pool(workers) as pool:
        for r, z, observations_for_seed, diffs in pool.imap(
            case, [(root, folder, c, digests) for c in TEST]
        ):
            rows.extend(r)
            goals.extend(z)
            observations.extend(observations_for_seed)
            changes.extend(diffs)
    out.update(
        summary=list(summaries(rows)),
        horizons=list(horizons(rows)),
        labels=list(labels(observations)),
        paired=list(contrasts(rows)),
        goals=goals,
        witnesses=observations,
        changes=changes,
    )
    for k, d in enumerate(DISTANCES):
        out["flights_" + str(k)] = [r for r in rows if r["distance"] == d]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    for name, rows in collect(args.root, args.stage, args.workers).items():
        table(args.root / (name + ".csv"), rows, bool(args.stage))
        print(name, len(rows))

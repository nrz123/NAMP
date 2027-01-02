"""Prespecified paired comparisons with clustered intervals and separate historical checks."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight247_summary import sign_test
from benchmarks.flight260 import ARMS, BATCHES, STRATA, scopes

EVENTS = ("success", "post", "boundary", "limit", "calls", "cpu")
METRICS = (
    "success",
    "post",
    "boundary",
    "limit",
    "contact",
    "cut",
    "late",
    "n_calls",
    "seconds",
)
HISTORY = tuple(f"R{i}" for i in range(256, 260))


def load(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def event_values(row):
    outcome = row["outcome"]
    assert outcome in EVENTS
    return (
        outcome == "success",
        outcome == "post",
        outcome == "boundary",
        outcome == "limit",
        outcome in ("post", "boundary"),
        outcome in ("cpu", "calls"),
        float(row["max_cpu"]) > 0.15,
        float(row["calls"]),
        float(row["cpu"]),
    )


def combine(data, history=False):
    by_key = defaultdict(dict)
    for r in data:
        if r["arm"] not in ARMS:
            continue
        key = (r["batch"], r["scene"], int(r["seed"]), r["task"])
        assert r["arm"] not in by_key[key]
        by_key[key][r["arm"]] = r
    blocks = HISTORY if history else BATCHES
    assert len(by_key) == 960 * len(blocks)
    index = {}
    for b in blocks:
        if history:
            from importlib import import_module

            groups = import_module(f"benchmarks.flight{b[1:]}").SCOPES
        else:
            groups = scopes(b)
        for group, ids in groups:
            for s in ids:
                assert s not in index
                index[s] = (b, group)
    assert Counter(k[2] for k in by_key) == {s: 4 for s in index}
    cases = []
    for (b, n, s, t), arms in sorted(by_key.items()):
        assert set(arms) == set(ARMS) and b == index[s][0]
        if not history:
            assert sorted(int(r["order"]) for r in arms.values()) == [1, 2, 3]
        cases.append(
            (
                dict(
                    batch=b,
                    scene=n,
                    seed=s,
                    task=t,
                    scope=index[s][1],
                    stream="a" if s % 2 else "b",
                ),
                arms,
            )
        )
    return cases


def matches(cases):
    for key, arms in cases:
        for ref in ARMS[1:]:
            a, b = arms[ref], arms["R256"]
            old, new = a["outcome"], b["outcome"]
            yield dict(
                **key,
                reference=ref,
                before=old,
                after=new,
                gain=int(new == "success") - int(old == "success"),
                avoided=int(old == "post") - int(new == "post"),
                delta_calls=int(b["calls"]) - int(a["calls"]),
                delta_cpu=round(float(b["cpu"]) - float(a["cpu"]), 8),
            )


def summary(name, arm, rows):
    n = len(rows)
    counts = Counter(r["outcome"] for r in rows)
    assert sum(counts.values()) == n and set(counts) <= set(EVENTS)
    cpu = np.array([float(r["cpu"]) for r in rows])
    peak = np.array([float(r["max_cpu"]) for r in rows])
    calls = sum(int(r["calls"]) for r in rows)
    return dict(
        scope=name,
        arm=arm,
        n=n,
        success=counts["success"],
        post=counts["post"],
        boundary=counts["boundary"],
        limit=counts["limit"],
        cuts=counts["calls"] + counts["cpu"],
        contact=counts["post"] + counts["boundary"],
        calls=calls,
        cpu=round(cpu.sum(), 8),
        mean_calls=calls / n,
        mean_ms=1000 * cpu.mean(),
        median_ms=1000 * np.median(cpu),
        p95_ms=1000 * np.quantile(cpu, 0.95),
        p95_peak_ms=1000 * np.quantile(peak, 0.95),
        late=int((peak > 0.15).sum()),
        steps_over150=sum(int(r["over150ms"]) for r in rows),
    )


def effects(matrix):
    # (..., arm, metric): sum first, so that failed and censored attempts remain in the costs.
    diffs = 100 * (matrix[..., 0:1, :] - matrix[..., 1:, :]) / 4
    diffs[..., -2:] = 100 * (matrix[..., 0:1, -2:] / matrix[..., 1:, -2:] - 1)
    return diffs


def intervals(seeds, groups, draws=20000):
    # Row i contains the sum of the four paired tasks belonging to seed i.
    # A single set of resampling weights applies to every method and endpoint.
    assert sum(groups) == len(seeds)
    rng = np.random.default_rng(260)
    samples = []
    for start in range(0, draws, 1000):
        size = min(1000, draws - start)
        weights = np.hstack([rng.multinomial(n, [1 / n] * n, size) for n in groups])
        means = weights @ seeds.reshape(len(seeds), -1) / len(seeds)
        samples.append(effects(means.reshape(size, *seeds.shape[1:])))
    return np.quantile(np.concatenate(samples), (0.025, 0.975), axis=0)


def contrast(name, cases):
    grouped = defaultdict(lambda: defaultdict(list))
    for k, arms in cases:
        grouped[k["batch"], k["scope"]][k["seed"]].append([event_values(arms[a]) for a in ARMS])
    blocks = [grouped[b] for b in sorted(grouped)]
    sample = np.array([block[s] for block in blocks for s in sorted(block)], dtype=float)
    assert sample.shape == (len(cases) // 4, 4, len(ARMS), len(METRICS))
    seeds = sample.sum(axis=1)
    changes = effects(seeds.mean(axis=0))
    lo, hi = intervals(seeds, list(map(len, blocks)))
    for i, ref in enumerate(ARMS[1:]):
        for j, metric in enumerate(METRICS):
            ratio = j >= len(METRICS) - 2
            diff = sample[:, :, 0, j] - sample[:, :, i + 1, j]
            # For event rows, plus counts new events and minus counts removed ones.
            sign_p = (
                ""
                if ratio
                else sign_test(
                    [dict(seed=k, gain=int(v)) for k, v in enumerate(diff.sum(axis=1))]
                )
            )
            yield dict(
                scope=name,
                reference=ref,
                metric=metric,
                unit="%" if ratio else "pp",
                n=len(cases),
                seeds=len(seeds),
                plus="" if ratio else int((diff > 0).sum()),
                minus="" if ratio else int((diff < 0).sum()),
                delta=changes[i, j],
                lo=lo[i, j],
                hi=hi[i, j],
                sign_p=sign_p,
            )


def decision(results):
    main = {r["metric"]: r for r in results if r["scope"] == "new" and r["reference"] == "D24"}
    passed = {
        "maintain": main["success"]["lo"] > -1.0,
        "calls": main["n_calls"]["hi"] < 0,
        "cpu": main["seconds"]["hi"] < 0,
        "collision": main["post"]["hi"] < 0,
    }
    return dict(
        **passed,
        joint=all(passed.values()),
        superior=main["success"]["lo"] > 0 and main["success"]["sign_p"] < 0.05,
    )


def analyze(source, out, repo):
    out.mkdir(exist_ok=True, parents=True)
    data = [r for b in BATCHES for r in load(source / f"episodes_{b}.csv")]
    old = [
        dict(r, batch=b)
        for b in HISTORY
        for r in load(repo / f"portability{b[1:]}/episodes.csv")
        if r["arm"] in ARMS
    ]
    new, history = combine(data), combine(old, True)
    assert {k["seed"] for k, _ in new}.isdisjoint(k["seed"] for k, _ in history)
    groups = [("new", new), ("history", history)]
    groups += [
        (b, [t for t in new + history if t[0]["batch"] == b]) for b in (*BATCHES, *HISTORY)
    ]
    groups += [(scope, [t for t in new if t[0]["scope"] == scope]) for scope, _ in STRATA]
    groups += [("stream_" + v, [t for t in new if t[0]["stream"] == v]) for v in ("a", "b")]
    stats = []
    tests = []
    for name, cases in groups:
        for arm in ARMS:
            stats.append(summary(name, arm, [rows[arm] for _, rows in cases]))
        tests.extend(contrast(name, cases))
    for p in (1, 2, 3):
        for a in ARMS:
            rows = [r for r in data if r["arm"] == a and int(r["order"]) == p]
            assert len(rows) == 960
            stats.append(summary(f"position_{p}", a, rows))
    write(out / "summary.csv", stats)
    write(out / "effects.csv", tests)
    write(out / "decision.csv", [decision(tests)])
    pairs = list(matches(new))
    write(out / "pairs.csv", pairs)
    write(out / "flips.csv", [r for r in pairs if r["gain"]])
    counts = Counter((r["reference"], r["before"], r["after"]) for r in pairs)
    write(
        out / "transitions.csv",
        [
            dict(reference=ref, before=a, after=b, count=counts[ref, a, b])
            for ref in ARMS[1:]
            for a in EVENTS
            for b in EVENTS
        ],
    )
    for effect in tests:
        if effect["scope"] == "new" and effect["metric"] in ("success", "post"):
            rows = [r for r in pairs if r["reference"] == effect["reference"]]
            assert (
                sum(r["gain"] if effect["metric"] == "success" else -r["avoided"] for r in rows)
                == effect["plus"] - effect["minus"]
            )
    print(decision(tests), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    analyze(args.source, args.out, Path(__file__).resolve().parents[1])

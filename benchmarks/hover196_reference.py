"""Common-reference test of whether a coarse chain covers the base fine trajectory."""

import argparse
from collections import Counter
from statistics import mean

from benchmarks.flight_trials import verify_csv
from benchmarks.hover180_paths import key
from benchmarks.hover196_paths import physical_prefix
from benchmarks.hover196_stats import PANELS
from experiments.hover180 import Hover, read
from experiments.hover196 import ARMS, CASES, ROOT
from namp.coordinates import FineFrame


def probabilities(frame, levels, truth):
    """Joint probability of the entire specified discrete prefix, with stopped mass left out."""
    g = levels[-1]
    by = {tuple(g["points"][i]): (d, edges) for i, d, edges in g["rows"]}
    point = tuple(g["points"][g["root"]])
    value = 1.0
    prefix = []
    for t, (s, event) in enumerate(truth, 1):
        if point not in by or by[point][0] != t:
            break
        edges = by[point][1]
        point = key(frame, levels, s)
        value *= sum(w for y, ev, w in edges if y and tuple(y) == point and ev == event)
        if not value:
            break
        assert 0 < value <= 1 + 1e-10
        prefix.append(value)
    return prefix


def measure(c):
    obj = read(ROOT / f"{c}.json.gz")
    t = obj["traces"]
    base = t["base"]
    frame = FineFrame(base["used"], base["origin"])
    env = Hover(c)
    rows = []
    for it, gs in enumerate(base["graphs"]):
        truth = physical_prefix(env, frame, gs[0])
        assert probabilities(frame, gs[:1], truth) == [1.0] * len(truth)
        for a in ARMS:
            levels = t[a]["graphs"][it]
            coarse = [
                probabilities(frame, levels[: j + 1], truth) for j in range(1, len(levels))
            ]
            for k in (8, 9, 10):
                if len(truth) < k:
                    continue
                # One level must support the full path, no splicing across scales.
                score = max(v[k - 1] if len(v) >= k else 0.0 for v in coarse)
                rows.append(dict(case=c, arm=a, it=it, k=k, prob=score))
    over = Counter()
    for i, r in enumerate(obj["flights"]["long6"]["records"]):
        if not r["stop"]:
            for lengths in r["lengths"]:
                depth = max(lengths[1:])
                over["past12"] += int(depth > 12)
                over["useful13"] += int(depth > 12 and i + 13 <= env.limit)
                over["past16"] += int(depth > 16)
    return rows, dict(case=c, **over)


def tables(data):
    rows = [r for group, _ in data for r in group]
    beyond = [r for _, r in data]
    summary = []
    for panel, ids in PANELS.items():
        subset = set(ids)
        for a in ARMS:
            for k in (8, 9, 10):
                group = [
                    r for r in rows if r["case"] in subset and r["arm"] == a and r["k"] == k
                ]
                summary.append(
                    dict(
                        panel=panel,
                        arm=a,
                        k=k,
                        eligible=len(group),
                        supported=sum(r["prob"] > 0 for r in group),
                        mean_probability=mean(r["prob"] for r in group) if group else None,
                        eligible_cases=len({r["case"] for r in group}),
                        supported_cases=len({r["case"] for r in group if r["prob"] > 0}),
                    )
                )
    return dict(reference=summary, deep=beyond)


def main(save):
    data = [measure(c) for c in CASES]
    for name, rows in tables(data).items():
        verify_csv(ROOT, name, rows, save)
        print("verified", name, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    main(ap.parse_args().save)

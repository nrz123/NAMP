"""Secondary R207 summaries. Separate flight starts from remaining goal distances."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from benchmarks.flight197 import table
from experiments.flight207 import ROOT, TEST
from scenarios.flight203 import TASKS


def read(root, key):
    with (root / f"{key}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def identifier(r):
    return r["seed"], r["task"], r["step"]


def coverage(timing, values):
    """Count genuine forward contacts when neither fine-level search reaches the goal."""
    rows = []
    for phase in ("miss", "before", "lost"):
        base = [
            r
            for r in timing
            if r["probe_hit"] == "0" and (phase == "miss" or r["phase"] == phase)
        ]
        for name, lo, hi in [
            ("all", 0, float("inf")),
            ("under1.2", 0, 1.2),
            ("1.2-2.4", 1.2, 2.4),
            ("2.4-3.6", 2.4, 3.6),
            ("from3.6", 3.6, float("inf")),
        ]:
            g = [r for r in base if lo <= float(r["distance"]) < hi]
            contacts = [r for r in g if r["group"] == "coarse"]
            matches = [values[identifier(r)] for r in contacts]
            safe = [r for r in matches if int(r["safe4"])]
            rows.append(
                dict(
                    phase=phase,
                    distance=name,
                    decisions=len(g),
                    flights=len({identifier(r)[:2] for r in g}),
                    contacts=len(contacts),
                    seeds=len({r["seed"] for r in contacts}),
                    flights_with_contact=len({identifier(r)[:2] for r in contacts}),
                    strict=sum(int(r["strict"]) for r in contacts),
                    full_toward=sum(float(r["full_speed"]) > 1e-6 for r in matches),
                    zero_toward=sum(float(r["other_speed"]) > 1e-6 for r in matches),
                    turned_toward=sum(
                        float(r["full_speed"]) > 1e-6 and float(r["other_speed"]) <= 1e-6
                        for r in matches
                    ),
                    turned_away=sum(
                        float(r["other_speed"]) > 1e-6 and float(r["full_speed"]) <= 1e-6
                        for r in matches
                    ),
                    full_advanced=sum(float(r["full_gain"]) > 1e-6 for r in safe),
                    zero_advanced=sum(float(r["other_gain"]) > 1e-6 for r in safe),
                    **{
                        k: sum(int(r[k]) for r in matches)
                        for k in (
                            "command",
                            "faster",
                            "slower",
                            "safe4",
                            "closer",
                            "farther",
                            "better",
                            "worse",
                            "win",
                            "loss",
                            "avoided",
                            "caused",
                        )
                    },
                )
            )
    return rows


def by_start(timing):
    episodes = defaultdict(list)
    for r in timing:
        episodes[identifier(r)[:2]].append(r)
    rows = []
    for cohort in ("all", "far", *TASKS):
        group = [
            g
            for (_, task), g in episodes.items()
            if cohort == "all" or cohort == task or (cohort == "far" and TASKS[task] >= 3.6)
        ]
        missed = [g for g in group if g[0]["probe_hit"] == "0"]

        def ahead(r):
            return r["phase"] == "before" and r["group"] == "coarse"

        rows.append(
            dict(
                cohort=cohort,
                flights=len(group),
                initial_miss=len(missed),
                first_step_contact=sum(ahead(g[0]) for g in missed),
                coarse_before=sum(any(ahead(r) for r in g) for g in missed),
                coarse_before_strict=sum(
                    any(ahead(r) and int(r["strict"]) for r in g) for g in missed
                ),
                later_hit=sum(any(r["phase"] == "first" for r in g) for g in missed),
                later_lost=sum(any(r["phase"] == "lost" for r in g) for g in missed),
                never_hit=sum(all(r["phase"] == "before" for r in g) for g in missed),
                coarse_then_hit=sum(
                    any(ahead(r) for r in g) and any(r["phase"] == "first" for r in g)
                    for g in missed
                ),
            )
        )
    return rows


def consistency(actions, winds):
    """Pair original plus three alternate winds by state; do not pool states."""
    lookup = {(*identifier(r), r["arm"]): r for r in actions}
    trials = defaultdict(dict)
    for r in winds:
        trials[(*identifier(r), r["arm"])][r["wind"]] = r
    rows = []
    for key, x in lookup.items():
        state, arm = key[:3], key[3]
        if arm == "full":
            continue
        ref = (*state, "full")
        assert trials[key].keys() == trials[ref].keys() and len(trials[key]) == 3
        pairs = [(lookup[ref], x)] + [(trials[ref][w], trials[key][w]) for w in trials[key]]
        gaps = [
            float(a["chosen" if i == 0 else "ret"]) - float(b["chosen" if i == 0 else "ret"])
            for i, (a, b) in enumerate(pairs)
        ]
        rows.append(
            dict(
                seed=state[0],
                task=state[1],
                step=state[2],
                group=x["group"],
                control=arm,
                wins=sum(int(a["success"]) > int(b["success"]) for a, b in pairs),
                losses=sum(int(a["success"]) < int(b["success"]) for a, b in pairs),
                better=sum(d > 1e-10 for d in gaps),
                worse=sum(d < -1e-10 for d in gaps),
                avg_return_delta=sum(gaps) / 4,
            )
        )
    return rows


def verify(root, write):
    timing = read(root, "timing")
    matches = {
        identifier(r): r
        for i in range(1, 9)
        for r in read(root, f"comparisons_{i}")
        if r["control"] == "zero" and r["group"] == "coarse"
    }
    assert sum(r["group"] == "coarse" for r in timing) == len(matches)

    starts = by_start(timing)
    dist = coverage(timing, matches)
    consistency_rows = consistency(read(root, "actions"), read(root, "winds"))
    assert starts[0]["flights"] == len(TEST) * len(TASKS)
    assert starts[0]["coarse_before"] == dist[5]["flights_with_contact"]
    for key, rows in [
        ("starts", starts),
        ("distance", dist),
        ("consistency", consistency_rows),
    ]:
        table(root / f"{key}.csv", rows, write)
        print(key, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    verify(args.root, args.write)

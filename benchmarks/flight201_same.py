"""Audit matched state timing and one-command effects. Repeated states are descriptive."""

from collections import defaultdict
from multiprocessing import get_context

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight200_cases import suffix
from benchmarks.flight201_cases import audit_passes
from experiments.flight197 import DISTANCES, Flight
from experiments.flight201 import LIMITS, TEST
from experiments.flight201_actions import replacements
from experiments.hover180 import read


def replay(job):
    root, c = job
    trials = read(root / f"{c}.json.gz")
    same = read(root / f"same_{c}.json.gz")
    actions = read(root / f"actions_{c}.json.gz")
    rows, bills = [], defaultdict(list)
    for k, (trial, seq, controls) in enumerate(zip(trials, same, actions, strict=True)):
        ref = trial["fixed"]
        e = Flight(c, DISTANCES[k])
        for t, (r, step, record) in enumerate(zip(ref["log"], seq, controls, strict=True)):
            assert set(step) == set(LIMITS)
            base = step["fixed"]
            assert dict(base, cpu=r["cpu"], state=r["state"]) == r
            contact = [bool(h[0]) for h in r["hits"]]
            group = "every" if all(contact) else "some" if any(contact) else "none"
            hits = int(sum(contact))
            event = ref["event"]
            assert record["cost"][0] == r["calls"]
            bills["replay"].append(record["cost"])
            outcomes = {}
            changes = replacements(step)
            for (a, arms), change in zip(changes.items(), record["changes"], strict=True):
                assert change["arms"] == arms and change["cost"][0] == step[arms[0]]["calls"]
                bills["replacement"].append(change["cost"])
                branch = change["branch"]
                alt, n, _ = suffix(e, e.s, t, a, branch)
                bills["continuation"].extend([x[1:] for x in branch["log"]])
                for arm in arms:
                    outcomes[arm] = (alt, n)
            for m, alt in step.items():
                calls, cpu = alt["calls"], alt["cpu"]
                bills[m].append((calls, cpu))
                counts = audit_passes(alt, m)
                assert alt["hits"][0][0] == r["hits"][0][0]
                assert alt["contacts"][0][0] == r["contacts"][0][0]
                assert len(alt["q"]) == 17 and np.isfinite(alt["q"]).all()
                if not counts["stops"]:
                    assert dict(alt, cpu=base["cpu"]) == base
                if not t:
                    fresh = trial[m]["log"][0]
                    assert dict(alt, cpu=fresh["cpu"], state=fresh["state"]) == fresh
                changed = m in outcomes
                result, n = outcomes.get(m, (event, len(seq) - t))
                rows.append(
                    dict(
                        seed=c,
                        distance=e.distance,
                        step=t + 1,
                        mode=m,
                        group=group,
                        first=int(contact[0]),
                        hits=hits,
                        passes=counts["passes"],
                        stops=counts["stops"],
                        early=int(bool(counts["stops"])),
                        expansions=counts["expansions"],
                        calls=calls,
                        cpu_ms=cpu * 1000,
                        sources=alt["sources"],
                        changed=int(changed),
                        best=int(np.argmax(alt["q"]) != np.argmax(r["q"])),
                        base=event,
                        event=result,
                        remaining=n,
                        wins=int(changed and result == 1 and event != 1),
                        losses=int(changed and result != 1 and event == 1),
                    )
                )
            e.step(r["action"])
            assert np.array_equal(e.s, r["state"])
        assert e.event(e.s) == event
    for series in bills.values():
        for pair in series:
            costs(*pair)
    return rows, bills


def matched(root, workers):
    raw = []
    bills = defaultdict(list)
    with get_context("fork").Pool(workers) as pool:
        for rows, log in pool.imap(replay, [(root, c) for c in TEST]):
            raw.extend(rows)
            for key, amounts in log.items():
                bills[key].extend(amounts)
    desc = []
    tables = {}
    for m in LIMITS:
        seq = [r for r in raw if r["mode"] == m]
        tables["matched_" + m] = seq
        for label in ("all", "every", "some", "none", "first_hit", "first_miss", *DISTANCES):
            group = [
                r
                for r in seq
                if label
                in (
                    "all",
                    r["group"],
                    "first_hit" if r["first"] else "first_miss",
                    r["distance"],
                )
            ]
            n = len(group)

            def total(key):
                return sum(r[key] for r in group)

            desc.append(
                dict(
                    mode=m,
                    subset=label,
                    n=n,
                    flights=len({(r["seed"], r["distance"]) for r in group}),
                    passes=total("passes"),
                    stops=total("stops"),
                    early=total("early"),
                    expansions=total("expansions") / total("passes"),
                    calls=total("calls") / n,
                    cpu_ms=total("cpu_ms") / n,
                    sources=total("sources") / n,
                    changed=total("changed"),
                    best=total("best"),
                    wins=total("wins"),
                    losses=total("losses"),
                )
            )
    tables["matched"] = desc
    tables["matched_budgets"] = [
        dict(
            mode=key,
            decisions=len(bills[key]),
            calls=sum(x[0] for x in bills[key]),
            cpu_s=sum(x[1] for x in bills[key]),
            max_calls=max(x[0] for x in bills[key]),
            max_cpu_s=max(x[1] for x in bills[key]),
        )
        for key in sorted(bills)
    ]
    return tables

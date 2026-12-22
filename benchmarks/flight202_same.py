"""Replay state-matched controls and single-command continuations on the real simulator."""

from collections import defaultdict
from multiprocessing import get_context

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight200_cases import suffix
from benchmarks.flight202_cases import audit, expected, timing
from experiments.flight197 import DISTANCES, Flight
from experiments.flight201_actions import replacements
from experiments.flight202 import MODES, TEST
from experiments.hover180 import read


def replay(spec):
    root, c = spec
    trials = read(root / f"{c}.json.gz")
    records = read(root / f"same_{c}.json.gz")
    bills = defaultdict(list)
    rows = []
    for k, (trial, episode) in enumerate(zip(trials, records, strict=True)):
        ref = trial["fixed"]
        e = Flight(c, DISTANCES[k])
        assert k == episode["k"] and episode["checkpoint"] == ref["checkpoint"]
        event = ref["event"]
        assert len(ref["log"]) == len(episode["log"])
        for t, (r, step) in enumerate(zip(ref["log"], episode["log"], strict=True)):
            plans = step["plans"]
            base = plans["fixed"]
            assert set(plans) == set(MODES) and dict(base, cpu=r["cpu"], state=r["state"]) == r
            hit = [bool(row[0]) for row in r["hits"]]
            category = "every" if all(hit) else "some" if any(hit) else "none"
            # Compare every unique alternate action from the same physical starting state.
            changes = replacements(plans)
            outcomes = {}
            # The generator orders alternatives by policy, the independent
            # grouping sorts their names. Match by command value, never by position.
            for item in step["trials"]:
                act = tuple(plans[item["arms"][0]]["action"])
                arms = changes.pop(act)
                assert sorted(arms) == sorted(item["arms"])
                branch = item["branch"]
                y, n, _ = suffix(e, e.s, t, act, branch)
                bills["continuation"].extend(row[1:] for row in branch["log"])
                for arm in arms:
                    outcomes[arm] = (y, n)
            assert not changes

            for arm in MODES:
                alt = plans[arm]
                counts = audit(alt, arm)
                bills[arm].append((alt["calls"], alt["cpu"]))
                assert len(alt["q"]) == 17 and np.isfinite(alt["q"]).all()
                assert alt["hits"][0][0] == r["hits"][0][0]
                assert np.max(np.abs(alt["action"])) <= 1
                if not t:
                    first = trial[arm]["log"][0]
                    assert dict(alt, cpu=first["cpu"], state=first["state"]) == first
                # A rule can diverge from the fixed planner only at its earliest
                # eligible level. Before that, both histories must coincide.
                schedule = list(expected(arm, base["hits"]))
                start = next((i for i, d in enumerate(schedule) if d < 3), None)
                if start is None:
                    assert dict(alt, cpu=base["cpu"]) == base
                else:
                    j = schedule[start]
                    assert list(map(len, alt["paths"][: start + 1])) == schedule[: start + 1]
                    for key in ("paths", "hits", "contacts", "nodes"):
                        assert base[key][:start] == alt[key][:start]
                        count = j if key == "paths" else j + 1
                        assert base[key][start][:count] == alt[key][start]
                changed = arm in outcomes
                result, n = outcomes.get(arm, (event, len(ref["log"]) - t))
                rows.append(
                    dict(
                        seed=c,
                        distance=e.distance,
                        step=t + 1,
                        arm=arm,
                        group=category,
                        first_hit=int(hit[0]),
                        hits=sum(hit),
                        passes=counts["passes"],
                        first_stop=0 if start is None else start + 1,
                        after_miss=timing(alt, arm)["after_miss"],
                        resume=counts["resume"],
                        stops=counts["stops"],
                        expansions=counts["expansions"],
                        calls=alt["calls"],
                        cpu_ms=1000 * alt["cpu"],
                        call_delta=alt["calls"] - r["calls"],
                        ms_delta=1000 * (alt["cpu"] - base["cpu"]),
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
        assert event == episode["event"] == e.event(e.s)
    for seq in bills.values():
        for pair in seq:
            costs(*pair)
    return rows, bills


def matched(root, workers):
    data = []
    bills = defaultdict(list)
    with get_context("fork").Pool(workers) as pool:
        for rows, log in pool.imap(replay, [(root, c) for c in TEST]):
            data.extend(rows)
            for key, seq in log.items():
                bills[key].extend(seq)
    summary = []
    tables = {}
    for arm in MODES:
        seq = [r for r in data if r["arm"] == arm]
        tables["matched_" + arm] = seq
        for label in (
            "all",
            "every",
            "some",
            "none",
            "first_hit",
            "first_miss",
            "after_miss",
            "resume",
            *DISTANCES,
        ):
            group = [
                r
                for r in seq
                if label
                in (
                    "all",
                    r["group"],
                    "first_hit" if r["first_hit"] else "first_miss",
                    "after_miss" if r["after_miss"] else None,
                    "resume" if r["resume"] else None,
                    r["distance"],
                )
            ]

            def total(key):
                return sum(r[key] for r in group)

            n = len(group)
            if not n:
                continue
            summary.append(
                dict(
                    arm=arm,
                    subset=label,
                    n=n,
                    flights=len({(r["seed"], r["distance"]) for r in group}),
                    triggered=sum(r["first_stop"] > 0 for r in group),
                    after_miss=total("after_miss"),
                    resume=total("resume"),
                    expansions=total("expansions") / total("passes"),
                    calls=total("calls") / n,
                    cpu_ms=total("cpu_ms") / n,
                    ms_delta=total("ms_delta") / n,
                    call_delta=total("call_delta") / n,
                    changed=total("changed"),
                    best=total("best"),
                    wins=total("wins"),
                    losses=total("losses"),
                )
            )
    tables["matched"] = summary
    tables["matched_budgets"] = [
        dict(
            arm=k,
            decisions=len(seq),
            calls=sum(a for a, b in seq),
            cpu_s=sum(b for a, b in seq),
            max_calls=max(a for a, b in seq),
            max_cpu_s=max(b for a, b in seq),
        )
        for k, seq in sorted(bills.items())
    ]
    return tables

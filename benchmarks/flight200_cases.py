"""Re-integrate all commands and verify paired state, timing and physical labels."""

from pathlib import Path

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import replay_goal
from benchmarks.flight200_cost import planning
from experiments.flight197 import DISTANCES, Flight
from experiments.flight197_run import flags
from experiments.flight200_actions import group
from experiments.flight200_run import ARMS, EPS
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from namp.training import _save


def band(gap):
    return "near" if gap <= 1.2 else "middle" if gap <= 2.4 else "far"


def meta(c, k, arm):
    return dict(seed=c, distance=DISTANCES[k], arm=arm)


def check_flight(c, k, arm, f, digests):
    assert (c, k, arm) == (f["seed"], f["k"], f["arm"])
    assert f["checkpoint"] == digests[stream(c), arm.split("_")[0]]
    e = Flight(c, DISTANCES[k])
    states = [e.s.copy()]
    log = f["log"]
    for r in log:
        assert not e.event(e.s) and e.steps < e.limit
        costs(r["calls"], r["cpu"])
        assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
        assert len(r["paths"]) == len(r["v"]) == len(r["codes"]) == len(r["contacts"]) in (3, 4)
        assert all(
            len(p) + 1 == len(h) == len(z)
            for p, h, z in zip(r["paths"], r["codes"], r["contacts"])
        )
        assert all(r[key] == v for key, v in flags(r).items())
        assert arm.endswith("_off") or not r["blocked"]
        assert np.max(np.abs(r["action"])) <= 1
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
        states.append(e.s.copy())
    assert e.event(e.s) == f["event"] and (f["event"] or e.steps == e.limit)
    return dict(
        **meta(c, k, arm),
        steps=e.steps,
        event=f["event"],
        success=int(f["event"] == 1),
        unsafe=int(f["event"] == -1),
        ret=e.gamma**e.steps * f["event"],
        **{
            x: sum(r[x] for r in log)
            for x in ("cpu", "calls", "fine", "moved", "strict", "extra", "blocked")
        },
        max_cpu=max(r["cpu"] for r in log),
        max_calls=max(r["calls"] for r in log),
    ), states


def suffix(e, s, t, a, branch):
    """Apply one substituted action, then the saved full-policy continuation."""
    seq = [a] + [x[0] for x in branch["log"]]
    n = len(seq)
    assert t + n <= e.limit and not e.event(s)
    for _, calls, cpu in branch["log"]:
        costs(calls, cpu)
    for j, act in enumerate(seq):
        assert np.max(np.abs(act)) <= 1 and not e.event(s)
        s = np.asarray(e.transition(s, np.asarray(act, float)), float)
        s[6:9] += e.wind[t + j]
    event = e.event(s)
    assert (event or t + n == e.limit) and event == branch["event"]
    assert np.array_equal(s, branch["end"])
    return event, n, event * e.gamma**n


def compare(e, s, t, x, ref, event, n):
    costs(x["calls"], x["cpu"])
    r0 = event * e.gamma**n
    diff = np.abs(np.subtract(x["action"], ref["action"]))
    if x["branch"] is None:
        assert not np.any(diff)
        alt, h, r1 = event, n, r0
    else:
        assert np.any(diff)
        alt, h, r1 = suffix(e, s, t, x["action"], x["branch"])
    gap = r0 - r1
    return dict(
        change=int(max(diff) > EPS),
        any_change=int(any(diff)),
        distance_action=np.linalg.norm(diff),
        best_change=int(np.argmax(x["q"]) != np.argmax(ref["q"])),
        dq=max(abs(np.subtract(x["q"], ref["q"]))),
        dv=ref["v"][-1] - x["v"][-1],
        event=alt,
        steps=h,
        ret=r1,
        gap=gap,
        better=int(gap > 1e-10),
        worse=int(gap < -1e-10),
        win=int(event == 1 and alt != 1),
        loss=int(event != 1 and alt == 1),
    )


def residual(e, s, t, commands):
    """Three real controls, with terminal stopping. Never feed this distance into planning."""
    for j, a in enumerate(commands[:3]):
        s = np.asarray(e.transition(s, a), float)
        s[6:9] += e.wind[t + j]
        event = e.event(s)
        if event == -1:
            return None
        if event == 1:
            return 0.0
    assert len(commands) >= 3
    return max(0.0, np.linalg.norm(s[:3] - e.goal) - e.radius)


def short_gain(e, s, t, log, x):
    if t + 3 > e.limit:
        return ""
    full = [a["action"] for a in log[t : t + 3]]
    branch = x["branch"]
    alt = full if branch is None else [x["action"]] + [item[0] for item in branch["log"][:2]]
    a, b = (residual(e, s, t, seq) for seq in (full, alt))
    return "" if a is None or b is None else b - a


def assess(c, k, arm, f, off, pairs, states):
    e = Flight(c, DISTANCES[k])
    frame = FineFrame(*f["frame"])
    rows = []
    goals = []
    log = f["log"]
    assert f["first"] == off["first"]
    for t, (r, a) in enumerate(zip(log, pairs, strict=True)):
        costs(*a["cost"])
        assert a["cost"][0] == r["calls"]
        x = a["off"]
        assert x["contacts"][0] == r["contacts"][0]
        if t == 0:
            alt = off["log"][0]
            assert all(
                x[z] == alt[z] for z in ("q", "v", "action", "calls", "blocked", "contacts")
            )
        s = states[t]
        dist = np.linalg.norm(e.goal - s[:3])
        n = len(log) - t
        event = f["event"]
        flags_off = flags(x)
        row = dict(
            **meta(c, k, arm),
            step=t + 1,
            gap_m=dist,
            band=band(dist),
            stage=group(r["fine"], r["moved"]),
            inclusive=group(r["fine"], r["coarse"]),
            first_stage=group(
                r["contacts"][0][0][0] > 0,
                any(z[0] > 0 and not z[1] for z in r["contacts"][0][1:]),
            ),
            fine=int(r["fine"]),
            coarse=int(r["moved"]),
            strict=int(r["strict"]),
            fine_physical=int(r["fine"] and r["exact"]),
            off_fine=int(flags_off["fine"]),
            clean=int(r["strict"] and not (flags_off["fine"] or x["exact"] or x["centers"])),
            root_fail=int(any(-1 in u[1:] for u in r["codes"])),
            root_goal=int(any(1 in u[1:] for u in r["codes"])),
            blocked=x["blocked"],
            nominal="",
            wind="",
            within="",
            exact_wind="",
            endpoint_code="",
            result=event,
            remaining=n,
            actual=event * e.gamma**n,
            short=short_gain(e, s, t, log, x),
            pos_short=short_gain(e, s, t, log, a["zero"]) if r["moved"] else "",
        )
        row.update(compare(e, s, t, x, r, event, n))
        if r["moved"]:
            z = a["zero"]
            assert z["contacts"][0][0] == r["contacts"][0][0]
            prob, edges = a["goal"]["path"]["goal"]
            depth = len(edges)
            path = a["goal"]["path"]
            assert not path["root_code"]
            h = np.left_shift(1, np.array(path["exp"][-1]))
            # A projected edge may preserve a physical GOAL even if the new
            # center is ordinary. Such a label requires a physical candidate.
            code = e.event(frame.physical(np.array(edges[-1][0]) * h))
            assert code == 1 or r["exact"], (c, k, t, arm, code, r["strict"])
            row["endpoint_code"] = code
            row["within"] = int(t + depth <= e.limit)
            detail = dict(
                **meta(c, k, arm),
                step=t + 1,
                stage=row["stage"],
                iteration=a["goal"]["iteration"] + 1,
                level=a["goal"]["level"],
                strict=row["strict"],
                depth=depth,
                endpoint_code=code,
                within=row["within"],
                probability=prob,
                borrowed=sum(x[-1] for x in edges),
            )
            for phy in ("nominal", "wind"):
                outcome = replay_goal(e, s, t, frame, a["goal"]["path"], phy == "wind")
                detail.update({phy + "_" + q: v for q, v in outcome.items()})
                row[phy] = int(outcome["event"] == 1)
            row["exact_wind"] = int(detail["wind_exact"])
            goals.append(detail)
            zero = compare(e, s, t, z, r, event, n)
            row.update({"pos_" + key: value for key, value in zero.items()})
        else:
            assert a["goal"] is None and "zero" not in a
            row.update(
                {
                    "pos_" + key: ""
                    for key in (
                        "change",
                        "any_change",
                        "distance_action",
                        "best_change",
                        "dq",
                        "dv",
                        "event",
                        "steps",
                        "ret",
                        "gap",
                        "better",
                        "worse",
                        "win",
                        "loss",
                    )
                }
            )
        rows.append(row)
    return rows, goals


def menu(e, states, records, rows, log, pairs):
    output = []
    if not records:
        return output
    for z in records["costs"]:
        costs(*z)
    for record in records["records"]:
        t = record["step"]
        row = rows[t]
        values = []
        events = []
        for a, b in zip(e.actions, record["trials"], strict=True):
            result, n, val = suffix(e, states[t], t, a, b)
            if np.array_equal(a, log[t]["action"]):
                assert result == row["result"] and n == row["remaining"]
            values.append(val)
            events.append(result)
        # Compare over the union of 17 controls and the two actual control choices.
        opts = [*values, row["actual"], row["ret"]]
        rep = record["retest"]
        fields = {
            k: "" for k in ("repeat_full", "repeat_off", "repeat_zero", "gain_off", "gain_zero")
        }
        if rep:
            import copy

            sim = copy.deepcopy(e)
            sim.steps = t
            sim.resample_future(rep["seed"])
            assert (
                rep["seed"] == 20000000 + 1000 * e.seed + 100 * DISTANCES.index(e.distance) + t
            )
            main, _, reward = suffix(sim, states[t], t, log[t]["action"], rep["full"])
            fields["repeat_full"] = main
            for key in ("off", "zero"):
                costs(*rep[key]["cost"])
                act = rep[key]["action"]
                assert act == pairs[t][key]["action"]
                event, _, score = suffix(sim, states[t], t, act, rep[key]["trial"])
                fields["repeat_" + key] = event
                fields["gain_" + key] = reward - score
            assert row["stage"] == "coarse"
        else:
            assert row["stage"] != "coarse"
        high = max(opts)
        best = max(values)
        output.append(
            dict(
                seed=e.seed,
                distance=e.distance,
                step=t + 1,
                subset=record["subset"],
                stage=row["stage"],
                wind=row["wind"],
                within=row["within"],
                strict=row["strict"],
                gap_m=row["gap_m"],
                informative=int(high - min(opts) > 1e-10),
                success_possible=int(high > 0),
                rep_success=sum(x == 1 for x in events),
                rep_best=best,
                best=high,
                top=int(row["actual"] >= high - 1e-10),
                off_top=int(row["ret"] >= high - 1e-10),
                top_q=int(values[int(np.argmax(log[t]["q"]))] >= best - 1e-10),
                regret=high - row["actual"],
                off_regret=high - row["ret"],
                **fields,
                **{"return_" + str(j): v for j, v in enumerate(values)},
            )
        )
    return output


def fine_sensitivity(rows, f, probes):
    for row, r, probe in zip(rows, f["log"], probes, strict=True):
        alt = probe["alt"]
        costs(*probe["cost"])
        costs(alt["calls"], alt["cpu"])
        assert probe["cost"][0] == r["calls"]
        assert alt["contacts"][0] == r["contacts"][0]
        diff = np.abs(np.subtract(r["action"], alt["action"]))
        row.update(
            fine_change=int(max(diff) > EPS),
            fine_distance_action=np.linalg.norm(diff),
            fine_best_change=int(np.argmax(r["q"]) != np.argmax(alt["q"])),
            fine_blocked=alt["blocked"],
        )


def staged(folder, c, k):
    def get(label):
        return read(folder / f"{c}_{k}_{label}.json.gz")

    data = {a: get(a) for a in (*ARMS, "pre_pairs", "post_pairs", "fine")}
    path = folder / f"{c}_{k}_actions.json.gz"
    data["actions"] = read(path) if path.exists() else None
    return data


def case(spec):
    root, folder, c, digests = spec
    path = Path(root) / f"{c}.json.gz"
    data = [staged(folder, c, k) for k in range(3)] if folder else read(path)
    flights, decisions, goals, menus = [], [], [], []
    selection = {}
    for k, item in enumerate(data):
        assert all(item[a]["frame"] == item["pre"]["frame"] for a in ARMS)
        for arm in ARMS:
            f = item[arm]
            flight, states = check_flight(c, k, arm, f, digests)
            flights.append(flight)
            if arm in ("pre", "post"):
                seq, detail = assess(
                    c, k, arm, f, item[arm + "_off"], item[arm + "_pairs"], states
                )
                goals.extend(detail)
                decisions.extend(seq)
                if arm == "post":
                    fine_sensitivity(seq, f, item["fine"])
                    selection[c, k] = dict(
                        log=[dict(fine=r["fine"], moved=r["moved"]) for r in f["log"]]
                    )
                    menus.extend(
                        menu(
                            Flight(c, DISTANCES[k]),
                            states,
                            item["actions"],
                            seq,
                            f["log"],
                            item["post_pairs"],
                        )
                    )
    if folder:
        _save(path, data)
    return (
        flights,
        decisions,
        goals,
        menus,
        selection,
        [row for item in data for row in planning(item)],
    )

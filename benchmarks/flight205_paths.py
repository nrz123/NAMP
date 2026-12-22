"""Audit R205 successor evidence and compare the two physical replay clocks."""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import cell
from benchmarks.flight204_motion import describe, fixed_record, inspect, ordinary
from experiments.flight197_run import flags
from experiments.flight205_run import eligible


def tag(arm):
    # The R204 verifier identifies root protection from the arm name.
    return arm.replace("guard", "root_guard")


def released(e, frame, levels, arm, cache):
    s = Counter()
    for path in levels[1:]:
        width = 1 << np.array(path["exp"][-1])
        opened = set()
        for point, hist in path["opened"]:
            assert "guard" in arm and eligible(hist) and point != path["root"]
            assert e.event(frame.physical(width * point)) == -1
            opened.add(tuple(point))
        assert len(opened) == len(path["opened"])
        s["released_points"] += len(opened)
        route = ordinary(path)[1:]
        matched = describe(e, frame, path, cache)["matched_edges"]
        indices = [i for i, y in enumerate(route) if y in opened]
        s["through"] += int(bool(indices))
        s["verified"] += int(bool(indices and indices[0] < matched))
        s["more"] += int(bool(indices and indices[0] + 1 < len(route)))
        s["verified_more"] += int(bool(indices and indices[0] + 1 < min(matched, len(route))))
        s["consecutive"] += int(any(i + 1 in indices for i in indices))
        s["consecutive_verified"] += int(
            any(i + 1 in indices and i + 1 < matched for i in indices)
        )
        # Live predecessor of the highest-probability earliest positive path.
        if path["goal"]:
            s["goal_paths"] += 1
            s["via_goal"] += int(
                any(ev == 0 and tuple(y) in opened for y, ev, *_ in path["goal"][1])
            )
    return s


def clock(e, frame, path):
    """Return each attempted exit, with failed attempts separately identifiable."""
    s = e.s.copy()
    at = cell(frame, path["exp"], s)
    t = 0
    for j, (y, code, _, a, borrow) in enumerate(path["modal"], 1):
        if y is None or code not in (-1, 0, 1) or t == e.limit:
            break
        start = t
        while t < e.limit:
            s = np.asarray(e.transition(s, a))
            s[6:9] += e.wind[t]
            t += 1
            dest = cell(frame, path["exp"], s)
            event = e.event(s)
            if dest != at or event:
                break
        ok = dest == tuple(y) and code == event
        yield dict(
            edge=j,
            start=start,
            duration=t - start,
            inferred=int(borrow),
            predicted=code,
            event=event,
            cell_match=int(dest == tuple(y)),
            matched=int(ok),
        )
        if not ok or event:
            break
        at = dest


def check_fixed(e, frame, data, digest, cache, historical=None):
    records = {}
    detail = {"seed": e.seed, "task": e.task, "sample": "old" if historical else "new"}
    times = []
    fine = data["root"]["levels"][0]
    for arm, x in data.items():
        assert (x["seed"], x["task"], x["arm"], x["checkpoint"]) == (
            e.seed,
            e.task,
            arm,
            digest,
        )
        a, b = x["levels"]
        costs(*x["cost"])
        assert b["exp"][-1] == [1] * 12 and a == fine
        z = fixed_record(e, frame, a, b, cache, tag(arm))
        z.update(released(e, frame, [a, b], arm, cache))
        q = list(clock(e, frame, b))
        assert sum(t["duration"] for t in q if t["matched"]) == z.get("equivalent", 0)
        times.extend(
            dict(seed=e.seed, task=e.task, sample=detail["sample"], arm=arm, **t) for t in q
        )
        code = int(b["modal"][0][1]) if b["modal"] else "blocked"
        z["after_c"] = int(z["live_match"] and len(ordinary(b)) > 2)
        z["physical_c"] = int(z["live_match"] and z.get("matched_edges", 0) > 0)
        z["physical_after_c"] = int(z["after_c"] and z.get("matched_edges", 0) > 1)
        z["two_after_c"] = int(z["live_match"] and len(ordinary(b)) > 3)
        records[arm] = z
        if arm != "base":
            for k in (
                "match",
                "live_match",
                "after_c",
                "physical_c",
                "physical_after_c",
                "two_after_c",
            ):
                detail[f"{arm}_{k}"] = z[k]
            detail[arm + "_event"] = code
        if historical and arm in ("root", "root_mask"):
            assert (
                historical[arm + "_event"] == str(code)
                and int(historical[arm + "_match"]) == z["match"]
            )
    ref = records["root_mask"]
    assert len({z["aac"] for z in records.values()}) == 1
    if historical:
        assert ref["aac"]
    if ref["aac"]:
        for k in (
            "center_neg",
            "target_failure",
            "wind_aac",
            "wind_safe",
            "still_aac",
            "matched_failure",
        ):
            detail[k] = ref[k]
        if historical:
            assert ref["center_neg"] == int(historical["start_failure"])
            assert ref["wind_aac"] == int(historical["wind_aac"])
    else:
        detail = None
    return records, detail, times


def delta(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))


def counterfactual(f):
    r = f["log"][0]
    x = f["zero"]
    assert bool(x) == flags(r)["strict"]
    if not x:
        return None
    costs(x["calls"], x["cpu"])
    assert np.isfinite(x["q"]).all() and len(x["q"]) == 17
    return dict(
        seed=f["seed"],
        task=f["task"],
        arm=f["arm"],
        q_change=delta(x["q"], r["q"]),
        v_change=abs(x["v"][-1] - r["v"][-1]),
        action_change=delta(x["action"], r["action"]),
        path_change=int(x["paths"] != r["paths"]),
        end_event=f["event"],
    )


def check_lock(e, frame, base, guard, cache):
    branch = base["locked"]
    ref = base["log"][0]
    r = branch["observation"]
    costs(r["calls"], r["cpu"])
    assert branch["checkpoint"] == base["checkpoint"] == guard["checkpoint"]
    assert r["paths"] == ref["paths"][: len(r["paths"])]
    assert branch["initial"][0][0] == base["initial"][0][0]
    span, _, _ = inspect(
        e, frame, dict(arm="root_guard", initial=branch["initial"], log=[r]), cache
    )
    z = Counter()
    for levels in branch["initial"]:
        z.update(released(e, frame, levels, "guard", cache))
    same = r["paths"] == guard["log"][0]["paths"]
    if same:
        for k in ("v", "calls", "contacts", "action", "q"):
            np.testing.assert_equal(r[k], guard["log"][0][k])
    return dict(
        seed=e.seed,
        task=e.task,
        complete=int(r["paths"] == ref["paths"]),
        adaptive_same=int(same),
        through=z["through"],
        consecutive=z["consecutive"],
        action_change=delta(ref["action"], r["action"]),
        q_change=delta(ref["q"], r["q"]),
        v_change=abs(ref["v"][-1] - r["v"][-1]),
        strict=int(flags(r)["strict"]),
        one=span["best_one"],
        span=span["best_span"],
        reach=span["best_reach"],
    )

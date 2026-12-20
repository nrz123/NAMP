"""复核 R172，重放主轨迹、分支、调度及计费，生成同状态配对结果。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.schedule172 import (
    ARCHIVE,
    ARMS,
    CAP,
    NEW,
    WINDOW,
    base,
    checked,
    picks,
    scores,
    target,
)
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV
from .learning import exact
from .reselect_paths import check_item
from .root_audit import horizons
from .schedule172_metrics import capped, margins, measure, trail


def check_leader(rows, items, j, restrict=False):
    v = scores(rows, items, restrict)
    assert np.isfinite(v[j])
    # 原执行保护只能在最高分非正且差距不超过限制时改变执行顺序。
    if v[j] < max(v):
        assert max(v) <= 0 and max(v) - v[j] <= base.CFG.escape_regret + 1e-10


def check_schedule(log, s, late, c, t):
    choices, rows = log["choices"], log["rows"]
    assert tuple(x["cmd"] for x in rows[:5]) == CODES
    assert 0 < log["base"] <= CAP
    for x in rows:
        assert base.command(x["action"]) == x["cmd"]
        assert abs(x["fail"] + x["u"] + x["closed"] - 1) < 1e-9
        assert np.isfinite([x["A"], x["depth"], x["q"], x["u"]]).all()
        h = min(base.CFG.depth, ENV.limit - s[2])
        assert x["priority"] == base.rules(x["q"], x["A"], x["depth"], x["u"], h)["priority"]
        assert bool(x["tail"]) == (x["u"] > 0)
        if x["tail"]:
            assert x["tail"]["seq"][0] == x["cmd"] and 0 < x["tail"]["mass"] <= x["u"] + 1e-10
    check_leader(rows, [], choices["A"])
    if "fixed" in log:
        f = log["fixed"]
        assert [x["index"] for x in f] == picks(rows)
        room = CAP - log["base"]
        for z in f:
            check_item(s, rows[z["index"]], z, room, late)
            room -= z["cost"]
        check_leader(rows, f, choices["B"])
        check_leader(rows, f, choices["C"], True)
        done = checked(rows, f)
        if not done:
            assert choices["A"] == choices["B"] == choices["C"]
        elif rows[choices["B"]]["cmd"] in done:
            assert choices["B"] == choices["C"]
    for key in "DR":
        if key not in log:
            continue
        data = log[key]
        seq = data["items"]
        trace = data["leaders"]
        assert (
            len(seq) + 1 == len(trace) <= 6
            and trace[0] == choices["A"]
            and trace[-1] == choices[key]
        )
        rng = np.random.default_rng([172, c, t - 1]) if key == "R" else None
        room = CAP - log["base"]
        visited = set()
        for h, z in enumerate(seq):
            i, stop = target(rows, seq[:h], trace[h], rng)
            assert not stop and i == z["index"] and room > 0
            assert rows[i]["cmd"] not in visited
            visited.add(rows[i]["cmd"])
            check_item(s, rows[i], z, room, late)
            room -= z["cost"]
            check_leader(rows, seq[: h + 1], trace[h + 1])
        i, stop = target(rows, seq, trace[-1], rng)
        assert i is None or room == 0
        assert data["stop"] == (stop or "limit")


def episode(r, out, q, late, plain=None):
    a, c, g = r["arm"], r["case"], r["stream"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and (a in "AB" or c == NEW.start):
        z = base.read(plain / f"{g}_{c}_{a}.json.gz")
        assert _digest(z) == _digest({k: r[k] for k in z})
    env = Buffer(c)
    steps = r["steps"]
    for t, (step, log) in enumerate(zip(steps, r["logs"], strict=True), 1):
        s = tuple(map(int, env.s))
        obs = a == "A" and t in WINDOW
        assert set(log["choices"]) == set("ABCDR" if obs else "ABC" if a in "BC" else "A" + a)
        check_schedule(log, s, late, c, t)
        if obs:
            key = dict(case=c, stream=g, step=t)
            results = {k: measure(log, k, q[s], late[s]) for k in "ABCDR"}
            assert results["B"]["paid"] == results["C"]["paid"]
            for k, v in results.items():
                out["offline"].append(
                    dict(**key, arm=k, stop=log[k]["stop"] if k in "DR" else "", **v)
                )
            for k in "DR":
                for z in trail(log, k, q[s]):
                    out["rounds"].append(dict(**key, arm=k, **z))
            gap = margins(log, q[s])
            if gap:
                out["margins"].append(dict(**key, **gap))
            out["capped"].append(dict(**key, **capped(log, q[s])))
        v = measure(log, a, q[s], late[s])
        assert step["action"] == log["rows"][log["choices"][a]]["action"]
        assert v["paid"] == step["cost"]
        assert 3 <= len(step["paths"]) <= 7 and all(len(w) == 3 for w in step["paths"])
        out["trajectory"].append(
            dict(
                **tag,
                step=t,
                stop=log["D"]["stop"] if a == "D" else "",
                **{
                    k: v[k]
                    for k in (
                        "cmd",
                        "hit",
                        "safe",
                        "switch",
                        "count",
                        "coverage",
                        "outside",
                        "unresolved",
                        "limit",
                        "paid",
                        "override",
                    )
                },
            )
        )
        check_state(env, step)
        assert stage(env) == step["reward"]
    assert env.event(env.s) or env.steps == env.limit
    assert sum(x["cost"] for x in steps) == r["calls"]
    out["episodes"].append(
        dict(
            **tag,
            success=int(not env.event(env.s)),
            steps=env.steps,
            calls=r["calls"],
            per_step=r["calls"] / env.steps,
            peak=max(x["cost"] for x in steps),
            discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(steps, 1)),
        )
    )


def prefixes(control, r):
    for x, y, u, v in zip(
        control["logs"], r["logs"], control["steps"], r["steps"], strict=False
    ):
        assert x["base"] == y["base"] and x["rows"] == y["rows"] and u["paths"] == v["paths"]
        for k in ("fixed", "D"):
            if k in x and k in y:
                assert x[k] == y[k]
        if u["action"] != v["action"]:
            break
        assert u["state"] == v["state"]


def contrast(out, group, label, metric, ds):
    d, lo, hi = interval(ds, lambda x: x["d"], list(NEW))
    p = (
        sign_test([sum(x["d"] for x in ds if x["case"] == s) for s in NEW])
        if metric == "success"
        else None
    )
    out["paired"].append(
        dict(
            group=group,
            contrast=label,
            metric=metric,
            n=len(ds),
            d=d,
            lo=lo,
            hi=hi,
            up=sum(x["d"] > 1e-10 for x in ds),
            down=sum(x["d"] < -1e-10 for x in ds),
            p=p,
        )
    )


def summarize(out):
    for group, arms, metrics in [
        ("episodes", ARMS, "success steps discounted calls per_step"),
        (
            "offline",
            "ABCDR",
            "hit regret safe harmed saved switch count coverage outside unresolved promoted bias over mae limit paid",
        ),
    ]:
        runs = {a: [r for r in out[group] if r["arm"] == a] for a in arms}
        for a, data in runs.items():
            out[group + "_summary"].append(
                dict(arm=a, n=len(data), **{k: avg(data, k) for k in metrics.split()})
            )
        for a, b in ["DB", "DA", "CB", "CA", "BA", "DC"] + (
            ["DR"] if group == "offline" else []
        ):
            pairs = list(zip(runs[a], runs[b], strict=True))
            assert all(
                (x["case"], x["stream"], x.get("step"))
                == (y["case"], y["stream"], y.get("step"))
                for x, y in pairs
            )
            for k in metrics.split():
                contrast(
                    out,
                    group,
                    a + "-" + b,
                    k,
                    [dict(case=x["case"], d=x[k] - y[k]) for x, y in pairs],
                )
    for n in (0, 1, 2):
        for a in "BC":
            rows = [r for r in out["offline"] if r["arm"] == a and r["count"] == n]
            out["restricted"].append(
                dict(
                    count=n,
                    arm=a,
                    n=len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in ("hit", "coverage", "outside", "harmed", "saved", "safe")
                    },
                    regret=avg(rows, "regret"),
                )
            )
    for k in ("error_gap", "exact_gap", "outside_error", "reviewed_error"):
        contrast(
            out, "margins", "B-C", k, [dict(case=x["case"], d=x[k]) for x in out["margins"]]
        )
    for k in ("hit", "loss"):
        contrast(
            out,
            "capped",
            "D-D2",
            k,
            [dict(case=x["case"], d=x["full_" + k] - x["two_" + k]) for x in out["capped"]],
        )


def audit(folder, pack, plain):
    folder.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    q = exact()
    late = horizons(ENV)[1]
    src = {g: _digest(base.read(base.checkpoint(g))) for g in "ab"}
    specs = [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 16):
        path = folder / f"batch_{i // 16:02}.json.gz"
        chunk = specs[i : i + 16]
        records = (
            [base.read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk]
            if pack
            else base.read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            assert (r["case"], r["stream"], r["arm"], r["source"]) == (c, g, a, src[g])
            if a == "A":
                control = r
            else:
                prefixes(control, r)
            if a == "B":
                fixed = r
            if a == "C":
                prefixes(fixed, r)
            episode(r, out, q, late, plain)
        if pack:
            _save(path, records)
    summarize(out)
    for k, data in out.items():
        rows = [
            {
                a: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
                for a, v in r.items()
            }
            for r in data
        ]
        verify_csv(folder, k, rows, bool(pack))
        print(k, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--plain", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack, args.plain)

"""独立回放 R171，重算含噪最优标签、可行路径、配对差与预测预算。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.reselect import ARCHIVE, ARMS, CAP, NEW, WINDOW, base, picks, values
from experiments.reselect_cases import prior
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV
from .learning import exact
from .reselect_paths import check_item, choice, flow
from .return_trace import optimal
from .root_audit import horizons
from .tail_audit import inspect_probe


def previous(folder, cases, out, q, late):
    path = folder / "prior.json.gz"
    data = [] if cases else base.read(path)
    for i, ((g, c, t), r, log) in enumerate(prior()):
        if cases:
            data.append(base.read(cases / f"{g}_{c}_{t}.json.gz"))
        item = data[i]
        assert (item["case"], item["stream"], item["step"]) == (c, g, t)
        s = tuple(map(int, r["steps"][t - 2]["state"]))
        rows = log["rows"]
        z = item["item"]
        b = log["probes"]["D"]
        j = picks(rows)[0]
        assert j == z["index"] == b["index"] == log["choices"]["A"]
        inspect_probe(b, s, rows, log["base"], j)
        v = flow(s, rows[j], q[s], b, z, CAP - log["base"], late)
        assert v["opportunity"]

        def cmd(extras):
            return rows[int(np.argmax(values(rows, extras)))]["cmd"]

        old = cmd([b])
        new = cmd([z])
        assert old == rows[log["choices"]["D"]]["cmd"]
        out["prior_cases"].append(
            dict(
                case=c,
                stream=g,
                step=t,
                **v,
                fixed_choice=old,
                reselected_choice=new,
                fixed_hit=optimal(q[s], CODES.index(old)),
                reselected_hit=optimal(q[s], CODES.index(new)),
            )
        )
    assert len(data) == 67
    if cases:
        _save(path, data)


def episode(r, out, q, late, plain=None):
    a, c, g = r["arm"], r["case"], r["stream"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and a in "AB":
        z = base.read(plain / f"{g}_{c}_{a}.json.gz")
        assert _digest(z) == _digest({k: r[k] for k in z})
    env = Buffer(c)
    steps = r["steps"]
    for t, (step, log) in enumerate(zip(steps, r["logs"], strict=True), 1):
        s = tuple(map(int, env.s))
        rows = log["rows"]
        assert tuple(x["cmd"] for x in rows[:5]) == CODES
        for x in rows:
            assert x["cmd"] == base.command(x["action"])
            assert abs(x["fail"] + x["u"] + x["closed"] - 1) < 1e-9
            assert np.isfinite([x["A"], x["depth"], x["q"], x["u"]]).all()
            target = min(base.CFG.depth, env.limit - env.steps)
            assert (
                x["priority"]
                == base.rules(x["q"], x["A"], x["depth"], x["u"], target)["priority"]
            )
            if x["priority"] > 0:
                assert (
                    x["tail"]["seq"][0] == x["cmd"] and 0 < x["tail"]["mass"] <= x["u"] + 1e-10
                )
        obs = a == "A" and t in WINDOW
        js = picks(rows)
        fixed, free = log["fixed"], log["free"]
        assert len(fixed) == int(bool(js) and (obs or a == "B"))
        assert [z["index"] for z in free] == (
            js[: 1 if a == "C" else 2] if obs or a in "CD" else []
        )
        assert set(log["choices"]) == set(ARMS if obs else "A" + a)
        if fixed:
            inspect_probe(fixed[0], s, rows, log["base"], js[0])
        room = CAP - log["base"]
        for z in free:
            check_item(s, rows[z["index"]], z, room, late)
            room -= z["cost"]
        first = free[0]["status"] if free else "none"
        other = free[1]["status"] if len(free) == 2 else "none"
        old = fixed[0]["status"] if fixed else "none"
        if obs:
            if js:
                result = flow(s, rows[js[0]], q[s], fixed[0], free[0], CAP - log["base"], late)
                out["paths"].append(dict(case=c, stream=g, step=t, **result))
            for method in ARMS:
                v = choice(rows, log, method, q[s], late[s])
                assert v["paid"] <= CAP
                out["offline"].append(
                    dict(
                        case=c,
                        stream=g,
                        arm=method,
                        step=t,
                        fixed=old,
                        first=first,
                        second=other,
                        **v,
                    )
                )
        v = choice(rows, log, a, q[s], late[s])
        assert step["action"] == rows[log["choices"][a]]["action"]
        assert 0 < log["base"] <= v["paid"] == step["cost"] <= CAP
        assert 3 <= len(step["paths"]) <= 7 and all(len(w) == 3 for w in step["paths"])
        out["trajectory"].append(
            dict(
                **tag,
                step=t,
                cmd=v["cmd"],
                hit=v["hit"],
                safe=v["safe"],
                switch=v["switch"],
                paid=v["paid"],
                fixed=old if a == "B" else "none",
                first=first if a in "CD" else "none",
                second=other if a == "D" else "none",
                second_cost=free[1]["cost"] if a == "D" and len(free) == 2 else 0,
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
        if x["free"] and y["free"]:
            assert x["free"][0] == y["free"][0]
        if x["fixed"] and y["fixed"]:
            assert x["fixed"] == y["fixed"]
        if u["action"] != v["action"]:
            break
        assert u["state"] == v["state"]


def summarize(out):
    for group, metrics in [
        ("episodes", "success steps discounted calls per_step"),
        ("offline", "hit regret safe safe_lost cut harmed saved over mae paid switch"),
    ]:
        runs = {a: [r for r in out[group] if r["arm"] == a] for a in ARMS}
        for a, data in runs.items():
            out[group + "_summary"].append(
                dict(arm=a, n=len(data), **{k: avg(data, k) for k in metrics.split()})
            )
        for a, b in ("BA", "CB", "CA", "DC", "DA", "DB"):
            pairs = list(zip(runs[a], runs[b], strict=True))
            assert all(
                (x["case"], x["stream"], x.get("step"))
                == (y["case"], y["stream"], y.get("step"))
                for x, y in pairs
            )
            for k in metrics.split():
                diffs = [dict(case=x["case"], d=x[k] - y[k]) for x, y in pairs]
                d, lo, hi = interval(diffs, lambda x: x["d"], list(NEW))
                p = (
                    sign_test([sum(x["d"] for x in diffs if x["case"] == s) for s in NEW])
                    if k == "success"
                    else None
                )
                out["paired"].append(
                    dict(
                        group=group,
                        contrast=a + "-" + b,
                        metric=k,
                        d=d,
                        lo=lo,
                        hi=hi,
                        up=sum(x["d"] > 1e-10 for x in diffs),
                        down=sum(x["d"] < -1e-10 for x in diffs),
                        p=p,
                    )
                )
            if group == "offline" and a + b in ("CB", "DC"):
                for label, restrict in [
                    ("all", lambda x: True),
                    (
                        "completed",
                        lambda x: (
                            x["fixed"] == "extended" and x["first"] not in ("none", "limit")
                            if a == "C"
                            else x["second"] not in ("none", "limit")
                        ),
                    ),
                ]:
                    sub = [(x, y) for x, y in pairs if restrict(x)]
                    for side in (a, b):
                        data = [x if side == a else y for x, y in sub]
                        out["matched"].append(
                            dict(
                                contrast=a + "-" + b,
                                scope=label,
                                arm=side,
                                n=len(data),
                                hit=sum(x["hit"] for x in data),
                                base_best=sum(x["base_best"] for x in data),
                                cut=sum(x["cut"] for x in data),
                                cut_amount=avg(data, "cut_amount"),
                                harmed=sum(x["harmed"] for x in data),
                                safe=sum(x["safe"] for x in data),
                                regret=avg(data, "regret"),
                                different=sum(x["cmd"] != y["cmd"] for x, y in sub),
                            )
                        )


def audit(folder, pack, plain, cases):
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
            if a == "C":
                single = r
            if a == "D":
                prefixes(single, r)
            episode(r, out, q, late, plain)
        if pack:
            _save(path, records)
    previous(folder, cases, out, q, late)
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
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack, args.plain, args.cases)

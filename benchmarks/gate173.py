"""独立回放 R173 五组结果，核对调用、分叉、同状态标签、失败见证及配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.gate173 import ARCHIVE, ARMS, CAP, NEW, WINDOW, base
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .gate173_metrics import check_log, first_change, measure, probes, safe_alternative
from .horizon_audit import avg, interval
from .horizon_paths import ENV, advance
from .learning import exact
from .reverse_audit import viable
from .root_audit import horizons

CONTRASTS = ("CA", "CB", "DC", "DA", "DB", "EA", "EB", "BA", "EC", "ED")


def episode(r, out, q, late, plain=None):
    a, c, g = r["arm"], r["case"], r["stream"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and (a in "AB" or c == NEW.start):
        z = base.read(plain / f"{g}_{c}_{a}.json.gz")
        assert _digest(z) == _digest({k: r[k] for k in z})
    env = Buffer(c)
    steps = r["steps"]
    tape = tuple(map(int, env.noise))
    legal = viable(tape)
    possible = tuple(env.s) in legal
    lost = None
    for t, (step, log) in enumerate(zip(steps, r["logs"], strict=True), 1):
        s = tuple(map(int, env.s))
        obs = a == "A" and t in WINDOW
        n = check_log(log, s, late, a != "A" or obs)
        if obs:
            key = dict(case=c, stream=g, step=t)
            results = {k: measure(log, k, q[s], late[s]) for k in ARMS}
            assert len({results[k]["paid"] for k in "BCDE"}) == 1
            for k, v in results.items():
                out["offline"].append(
                    dict(
                        **key,
                        arm=k,
                        completed=n,
                        eligible=len(log["items"]),
                        possible=int(None in late[s]),
                        **v,
                    )
                )
            for z in probes(log, q[s]):
                out["probes"].append(dict(**key, **z))
        v = measure(log, a, q[s], late[s])
        assert step["action"] == log["rows"][log["choices"][a]]["action"]
        assert 0 < log["base"] <= v["paid"] == step["cost"] <= CAP
        assert 3 <= len(step["paths"]) <= 7 and all(len(w) == 3 for w in step["paths"])
        paid = log["items"] if a != "A" else []
        extra = v["paid"] - log["base"]
        failed = s in legal and v["cmd"] not in legal[s]
        if failed:
            assert lost is None
            lost = t
            witness = safe_alternative(s, tape, legal, q)
            assert witness[0] != v["cmd"] and len(witness) + s[2] == env.limit
            out["failures"].append(
                dict(
                    **tag,
                    step=t,
                    x=s[0],
                    y=s[1],
                    noise=tape[t - 1],
                    chosen=v["cmd"],
                    alternative=witness[0],
                    completed=n if a != "A" else 0,
                    original=base.command(log["rows"][log["choices"]["A"]]["action"]),
                    witness="/".join(map(str, witness)),
                    end=len(steps),
                )
            )
        out["trajectory"].append(
            dict(
                **tag,
                step=t,
                eligible=len(paid),
                completed=n if a != "A" else 0,
                limited=int(any(z["status"] == "limit" for z in paid)),
                extra=extra,
                fallback_cost=extra if a == "D" and n < 2 else 0,
                skippable=extra if a == "D" and len(paid) < 2 else 0,
                viable=int(s in legal),
                lost=int(failed),
                **{
                    k: v[k]
                    for k in (
                        "cmd",
                        "hit",
                        "regret",
                        "safe",
                        "switch",
                        "outside",
                        "paid",
                        "override",
                    )
                },
            )
        )
        check_state(env, step)
        assert (
            tuple(env.s) == advance(s, v["cmd"], tape[t - 1]) and stage(env) == step["reward"]
        )
    assert env.event(env.s) or env.steps == env.limit
    assert sum(x["cost"] for x in steps) == r["calls"]
    success = int(not env.event(env.s))
    assert success == int(possible and lost is None)
    out["episodes"].append(
        dict(
            **tag,
            success=success,
            steps=env.steps,
            calls=r["calls"],
            per_step=r["calls"] / env.steps,
            peak=max(x["cost"] for x in steps),
            discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(steps, 1)),
            start_viable=int(possible),
            lost=lost,
        )
    )
    return success


def compare_group(group, out, q, late, plain):
    runs = {r["arm"]: r for r in group}
    assert list(runs) == list(ARMS)
    c, g = group[0]["case"], group[0]["stream"]
    legal = viable(tuple(map(int, Buffer(c).noise)))
    ok = {a: episode(r, out, q, late, plain) for a, r in runs.items()}
    for a, b in CONTRASTS:
        v = first_change(runs[a], runs[b], q, late, legal)
        if v["step"] is None:
            assert ok[a] == ok[b]
        elif v["same_history"]:
            if a + b in ("CB", "DA"):
                assert v["count"] == 2
            if a + b == "DC":
                assert v["count"] == 1
        out["first_changes"].append(
            dict(
                case=c,
                stream=g,
                contrast=a + "-" + b,
                **v,
                left_success=ok[a],
                right_success=ok[b],
            )
        )


def paired(out, group, label, metric, ds):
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
    for group, metrics in [
        ("episodes", "success steps discounted calls per_step"),
        ("offline", "hit regret safe harmed saved switch coverage outside bias over mae paid"),
    ]:
        runs = {a: [r for r in out[group] if r["arm"] == a] for a in ARMS}
        for a, data in runs.items():
            out[group + "_summary"].append(
                dict(arm=a, n=len(data), **{k: avg(data, k) for k in metrics.split()})
            )
        for a, b in CONTRASTS:
            pairs = list(zip(runs[a], runs[b], strict=True))
            assert all(
                (x["case"], x["stream"], x.get("step"))
                == (y["case"], y["stream"], y.get("step"))
                for x, y in pairs
            )
            for k in metrics.split():
                paired(
                    out,
                    group,
                    a + "-" + b,
                    k,
                    [dict(case=x["case"], d=x[k] - y[k]) for x, y in pairs],
                )
            if group == "offline" and a + b in ("CB", "DC", "CA", "DA"):
                for n in (1, 2):
                    for k in ("hit", "regret"):
                        paired(
                            out,
                            f"completed_{n}",
                            a + "-" + b,
                            k,
                            [
                                dict(case=x["case"], d=x[k] - y[k])
                                for x, y in pairs
                                if x["completed"] == n
                            ],
                        )
    for n in (0, 1, 2):
        for a in ARMS:
            rows = [r for r in out["offline"] if r["arm"] == a and r["completed"] == n]
            out["strata"].append(
                dict(
                    completed=n,
                    arm=a,
                    n=len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in (
                            "hit",
                            "coverage",
                            "outside",
                            "harmed",
                            "saved",
                            "safe",
                            "possible",
                        )
                    },
                    regret=avg(rows, "regret"),
                    over=avg(rows, "over"),
                    mae=avg(rows, "mae"),
                )
            )
    for a in ARMS:
        data = [r for r in out["trajectory"] if r["arm"] == a]
        out["cost"].append(
            dict(
                arm=a,
                steps=len(data),
                zero=sum(r["completed"] == 0 for r in data),
                one=sum(r["completed"] == 1 for r in data),
                two=sum(r["completed"] == 2 for r in data),
                **{
                    k: sum(r[k] for r in data)
                    for k in ("paid", "extra", "limited", "fallback_cost", "skippable")
                },
                peak=max(r["paid"] for r in data),
            )
        )
    for n in (1, 2):
        data = [r for r in out["probes"] if r["status"] != "limit" and r["count"] == n]
        out["weights"].append(
            dict(
                count=n,
                n=len(data),
                weight=avg(data, "weight"),
                **{
                    k: sum(abs(r[k]) for r in data) / len(data) if data else None
                    for k in ("raw", "full", "weighted")
                },
            )
        )


def audit(folder, pack, plain):
    folder.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    q = exact()
    late = horizons(ENV)[1]
    src = {g: _digest(base.read(base.checkpoint(g))) for g in "ab"}
    specs = [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 20):
        path = folder / f"batch_{i // 20:02}.json.gz"
        chunk = specs[i : i + 20]
        records = (
            [base.read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk]
            if pack
            else base.read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            assert (r["case"], r["stream"], r["arm"], r["source"]) == (c, g, a, src[g])
        for h in range(0, len(records), 5):
            compare_group(records[h : h + 5], out, q, late, plain)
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

"""复核 R175 同状态排序、含噪闭环、时序和配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.share175 import ARCHIVE, ARMS, CAP, NEW, WINDOW, base
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .budget174 import first_change
from .flight_trials import check_state, verify_csv
from .gate173_metrics import safe_alternative
from .horizon_audit import avg, interval
from .horizon_paths import ENV, advance
from .learning import exact
from .reverse_audit import viable
from .root_audit import horizons
from .share175_metrics import metrics, retention, verify

CONTRASTS = (
    "FB",
    "FC",
    "FD",
    "FE",
    "FA",
    "CA",
    "CB",
    "DC",
    "DA",
    "DB",
    "EA",
    "EB",
    "BA",
    "EC",
    "ED",
)


def episode(r, out, q, late, plain=None):
    a, c, g = r["arm"], r["case"], r["stream"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and (a in "ABC" and c in NEW[::4] or c == NEW.start):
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
        verify(log, s, late)
        assert set(log["choices"]) == set(ARMS if obs else "A" + a)
        if obs:
            key = dict(case=c, stream=g, step=t)
            for k in ARMS:
                v = metrics(log, k, q[s], late[s])
                out["offline"].append(dict(**key, arm=k, possible=int(None in late[s]), **v))
            same = out["offline"][-len(ARMS) :]
            for m in same[1:]:
                m["outcome"] = retention(m, same[1]) if m["eligible"] else "absent"
            same[0]["outcome"] = "baseline"
        v = metrics(log, a, q[s], late[s])
        assert step["action"] == log["rows"][log["choices"][a]]["action"]
        assert 0 < log["base"] <= v["paid"] == step["cost"] <= CAP
        assert 3 <= len(step["paths"]) <= 7 and all(len(w) == 3 for w in step["paths"])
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
                    completed=v["completed"],
                    original=base.command(log["rows"][log["choices"]["A"]]["action"]),
                    witness="/".join(map(str, witness)),
                    end=len(steps),
                )
            )
        out["trajectory"].append(
            dict(**tag, step=t, viable=int(s in legal), lost=int(failed), **v)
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
    for group, names in [
        ("episodes", "success steps discounted calls per_step"),
        (
            "offline",
            "hit regret safe harmed saved switch coverage bias over mae paid first second pair negative failed first_depth limited uncommitted",
        ),
    ]:
        runs = {a: [r for r in out[group] if r["arm"] == a] for a in ARMS}
        for a, data in runs.items():
            out[group + "_summary"].append(
                dict(arm=a, n=len(data), **{k: avg(data, k) for k in names.split()})
            )
        for a, b in CONTRASTS:
            pairs = list(zip(runs[a], runs[b], strict=True))
            assert all(
                (x["case"], x["stream"], x.get("step"))
                == (y["case"], y["stream"], y.get("step"))
                for x, y in pairs
            )
            for k in names.split():
                paired(
                    out,
                    group,
                    a + "-" + b,
                    k,
                    [dict(case=x["case"], d=x[k] - y[k]) for x, y in pairs],
                )

    for a in ARMS:
        data = [r for r in out["trajectory"] if r["arm"] == a]
        assert all(r["paid"] <= CAP and r["extra"] == r["cost1"] + r["cost2"] for r in data)
        out["cost"].append(
            dict(
                arm=a,
                n=len(data),
                peak=max(r["paid"] for r in data),
                **{
                    k: sum(r[k] for r in data)
                    for k in (
                        "paid",
                        "extra",
                        "uncommitted",
                        "first",
                        "second",
                        "pair",
                        "negative",
                        "seen_cut",
                        "failed",
                        "limited",
                        "switch",
                        "override",
                    )
                },
            )
        )
        for lo, hi in ((1, 5), (6, 8), (9, 10), (11, 16), (17, 24)):
            phase = [x for x in data if lo <= x["step"] <= hi]
            out["phases"].append(
                dict(
                    arm=a,
                    start=lo,
                    end=hi,
                    n=len(phase),
                    **{
                        k: sum(r[k] for r in phase)
                        for k in (
                            "first",
                            "second",
                            "pair",
                            "negative",
                            "seen_cut",
                            "extra",
                            "lost",
                            "switch",
                        )
                    },
                    timely=sum(r["viable"] * r["negative"] for r in phase),
                )
            )
    for group in ("offline", "trajectory"):
        for a in "BCDEF":
            data = [r for r in out[group] if r["arm"] == a and r["eligible"] == 2]
            for share in sorted(set(r["share"] for r in data)):
                z = [r for r in data if r["share"] == share]
                out["allocation"].append(
                    dict(
                        group=group,
                        arm=a,
                        share=share,
                        n=len(z),
                        **{
                            k: sum(x[k] for x in z)
                            for k in (
                                "first",
                                "second",
                                "pair",
                                "negative",
                                "seen_cut",
                                "raised",
                                "switch",
                                "hit",
                                "paid",
                                "cost1",
                                "cost2",
                            )
                        },
                        depth=avg(z, "first_depth"),
                        regret=avg(z, "regret"),
                    )
                )
    for a in "BCDEF":
        rows = [r for r in out["offline"] if r["arm"] == a]
        for kind in ("retained", "seen_cut", "not_seen", "nonnegative", "unresolved", "absent"):
            z = [r for r in rows if r["outcome"] == kind]
            out["retention"].append(
                dict(
                    arm=a,
                    kind=kind,
                    n=len(z),
                    **{
                        k: sum(r[k] or 0 for r in z)
                        for k in (
                            "hit",
                            "safe",
                            "first_optimal",
                            "first_safe",
                            "failed",
                            "harmed",
                            "saved",
                            "switch",
                        )
                    },
                    kept_first=sum(r["cmd"] == r["first_cmd"] for r in z),
                    regret=avg(z, "regret"),
                )
            )
    for ab in CONTRASTS:
        z = [
            r
            for r in out["first_changes"]
            if r["contrast"] == ab[0] + "-" + ab[1] and r["step"] is not None
        ]
        out["timing"].append(
            dict(
                contrast=ab[0] + "-" + ab[1],
                n=len(z),
                same_history=sum(r["same_history"] for r in z),
                median=float(np.median([r["step"] for r in z])) if z else None,
                viable=sum(r["viable"] for r in z),
                **{
                    f"{side}_{stat}": sum(
                        r["tape_" + side] * (1 if stat == "keep" else r[side + "_success"])
                        for r in z
                    )
                    for side in ["left", "right"]
                    for stat in ["keep", "won"]
                },
                left_only=sum(r["tape_left"] > r["tape_right"] for r in z),
                right_only=sum(r["tape_left"] < r["tape_right"] for r in z),
            )
        )


def audit(folder, pack, plain):
    folder.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    q = exact()
    late = horizons(ENV)[1]
    src = {g: _digest(base.read(base.checkpoint(g))) for g in "ab"}
    specs = [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 24):
        path = folder / f"batch_{i // 24:02}.json.gz"
        chunk = specs[i : i + 24]
        records = (
            [base.read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk]
            if pack
            else base.read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            assert (r["case"], r["stream"], r["arm"], r["source"]) == (c, g, a, src[g])
        for h in range(0, len(records), 6):
            compare_group(records[h : h + 6], out, q, late, plain)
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

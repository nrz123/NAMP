"""复核 R176 同状态排序、含噪闭环、时序和配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.repair176 import ARCHIVE, ARMS, CAP, NEW, WINDOW, base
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
from .repair176_metrics import metrics, verify
from .reverse_audit import viable
from .root_audit import horizons

CONTRASTS = ("CB", "DB", "EB", "BA", "CA", "DA", "EA", "EC", "DC", "ED")


def episode(r, out, q, late, plain=None):
    a, c, g = r["arm"], r["case"], r["stream"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and (a in "AB" and c in NEW[::4] or c == NEW.start):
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
                v = metrics(log, k, q[s], s, late)
                out["offline"].append(dict(**key, arm=k, possible=int(None in late[s]), **v))
        v = metrics(log, a, q[s], s, late)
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
            "hit regret safe harmed saved switch coverage bias over mae paid first second pair negative false_after penalty_after repair_cost uncommitted shadow_hit",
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
        assert all(
            r["paid"] <= CAP and r["extra"] == r["cost1"] + r["cost2"] + r["repair_cost"]
            for r in data
        )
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
                        "recovered",
                        "repair_cost",
                        "adopted",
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
                            "recovered",
                            "extra",
                            "lost",
                            "switch",
                        )
                    },
                    timely=sum(r["viable"] * r["negative"] for r in phase),
                )
            )
    primary = sorted(
        [
            r
            for r in out["paired"]
            if r["metric"] == "success" and r["contrast"] in ("C-B", "D-B", "E-B")
        ],
        key=lambda r: r["p"],
    )
    p = 0
    for i, r in enumerate(primary):
        p = max(p, min(1, (3 - i) * r["p"]))
        out["primary"].append(dict(**r, holm=p))
    for group in ("offline", "trajectory"):
        for a in "BCDE":
            data = [r for r in out[group] if r["arm"] == a and r["negative"]]
            zz = [r for r in data if r["repairable"]]
            out["breakdown"].append(
                dict(
                    group=group,
                    arm=a,
                    n=len(zz),
                    **{
                        reason: sum(r["reason"] == reason for r in zz)
                        for reason in "no_trigger late not_covered budget lost_again not_adopted recovered".split()
                    },
                    **{
                        f"rank{i}": sum(r["rank_at_loss"] == i for r in zz) for i in range(1, 5)
                    },
                )
            )
            for kind in ("all", "no_option", "first_loss", "later_loss", "still_safe"):
                z = [r for r in data if kind == "all" or r["kind"] == kind]
                out["attribution"].append(
                    dict(
                        group=group,
                        arm=a,
                        kind=kind,
                        n=len(z),
                        **{
                            k: sum(r[k] for r in z)
                            for k in "triggered too_late attempt trials finished n_done adopted found recovered selected spoiled false_before false_after penalty_before penalty_after direct_switch repair_cost".split()
                        },
                        kept=sum(r["cmd"] == r["first_cmd"] for r in z),
                        timely=sum(
                            r["attempt"] and r["alt_step"] <= r["nominal_lost"]
                            for r in z
                            if r["repairable"]
                        ),
                    )
                )
    for a in ARMS:
        data = [r for r in out["offline"] if r["arm"] == a]
        optimal_neg = [r for r in data if r["false_before"]]
        out["penalties"].append(
            dict(
                arm=a,
                n=len(data),
                **{
                    k: sum(r[k] for r in data)
                    for k in "original_optimal original_cut original_excluded cut_harmed excluded_harmed harmed saved first_optimal false_before false_after".split()
                },
                lighter=sum(r["penalty_after"] < r["penalty_before"] for r in optimal_neg),
                wrong_direction=sum(
                    r["first_error"] <= 0 and r["false_after"] for r in optimal_neg
                ),
                further=sum(
                    abs(r["first_error"]) + 1e-10 < abs(r["adjusted_error"])
                    for r in optimal_neg
                ),
                missed=sum(r["cmd"] != r["first_cmd"] for r in optimal_neg),
                mean_penalty=avg(optimal_neg, "penalty_after"),
            )
        )
    b = [r for r in out["offline"] if r["arm"] == "B"]
    for a in "CDE":
        data = [r for r in out["offline"] if r["arm"] == a]
        pairs = list(zip(data, b, strict=True))
        assert all(
            r["delta_before"] == y["delta_before"] and r["kind"] == y["kind"] for r, y in pairs
        )
        out["changes"].append(
            dict(
                arm=a,
                n=len(data),
                pair_loss=sum(y["pair"] - r["pair"] for r, y in pairs),
                budget_switch=sum(y["cmd"] != r["shadow"] for r, y in pairs),
                budget_gain=sum(r["shadow_hit"] - y["hit"] for r, y in pairs),
                direct_switch=sum(r["direct_switch"] for r in data),
                direct_gain=sum(r["hit"] - r["shadow_hit"] for r in data),
                net_switch=sum(r["cmd"] != y["cmd"] for r, y in pairs),
                net_gain=sum(r["hit"] - y["hit"] for r, y in pairs),
                fixed=sum(
                    y["false_after"]
                    and y["cmd"] != y["first_cmd"]
                    and r["cmd"] == r["first_cmd"]
                    for r, y in pairs
                ),
                newly_missed=sum(
                    y["false_after"]
                    and y["cmd"] == y["first_cmd"]
                    and r["cmd"] != r["first_cmd"]
                    for r, y in pairs
                ),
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

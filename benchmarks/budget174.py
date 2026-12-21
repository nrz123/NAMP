"""复核 R174 同状态排序、含噪闭环、时序和配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.budget174 import ARCHIVE, ARMS, CAP, NEW, WINDOW, base
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .budget174_metrics import metrics, verify
from .flight_trials import check_state, verify_csv
from .gate173_metrics import safe_alternative
from .gate173_timing import audit as timing
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, advance
from .learning import exact
from .return_trace import optimal
from .reverse_audit import viable
from .root_audit import horizons

CONTRASTS = ("CA", "CB", "DC", "DA", "DB", "EA", "EB", "BA", "EC", "ED")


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
                v = metrics(log, k, q[s], late[s])
                out["offline"].append(dict(**key, arm=k, possible=int(None in late[s]), **v))
                if k == "A":
                    continue
                for item in log["data"][k]["items"]:
                    if item["status"] == "limit":
                        continue
                    row = log["rows"][item["index"]]
                    j = CODES.index(row["cmd"])
                    h = len(item["seq"])
                    orig = len(row["tail"]["seq"])
                    error = row["q"] - q[s][j]
                    out["probes"].append(
                        dict(
                            **key,
                            arm=k,
                            cmd=row["cmd"],
                            status=item["status"],
                            depth=h,
                            target=orig,
                            short=int(h < orig and item["status"] == "extended"),
                            best=optimal(q[s], j),
                            raw=error,
                            delta=item["delta"],
                            adjusted=error + item["delta"],
                        )
                    )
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


def first_change(x, y, q, late, legal):
    """共同前缀上首次实际调档量分叉。连续拟合同档但动作不同会影响后续证据，单独记录。"""
    env = base.Meter(x["case"])
    same = True
    for t, (left, right, left_log, right_log) in enumerate(
        zip(x["steps"], y["steps"], x["logs"], y["logs"], strict=False), 1
    ):
        if same:
            assert (
                left_log["base"] == right_log["base"]
                and left_log["rows"] == right_log["rows"]
                and left["paths"] == right["paths"]
            )
            for k in left_log["data"].keys() & right_log["data"].keys():
                assert left_log["data"][k] == right_log["data"][k]
                assert left_log["choices"][k] == right_log["choices"][k]
        s = tuple(map(int, env.s))
        a, b = base.command(left["action"]), base.command(right["action"])
        if a != b:
            i, j = CODES.index(a), CODES.index(b)
            return dict(
                step=t,
                same_history=int(same),
                x=s[0],
                y=s[1],
                left=a,
                right=b,
                viable=int(s in legal),
                gain=q[s][i] - q[s][j],
                nominal_left=int(late[s][i] is None),
                nominal_right=int(late[s][j] is None),
                tape_left=int(a in legal.get(s, ())),
                tape_right=int(b in legal.get(s, ())),
            )
        same = same and left["action"] == right["action"]
        assert left["state"] == right["state"]
        env.step(left["action"])
    assert len(x["steps"]) == len(y["steps"])
    return dict.fromkeys(
        (
            "step",
            "same_history",
            "x",
            "y",
            "left",
            "right",
            "viable",
            "gain",
            "nominal_left",
            "nominal_right",
            "tape_left",
            "tape_right",
        )
    )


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
            "hit regret safe harmed saved switch coverage bias over mae paid pair full depth limited uncommitted",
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
        pairs = [r for r in data if r["pair"]]
        out["cost"].append(
            dict(
                arm=a,
                steps=len(data),
                peak=max(r["paid"] for r in data),
                **{
                    k: sum(r[k] for r in data)
                    for k in (
                        "pair",
                        "full",
                        "limited",
                        "forecast",
                        "paid",
                        "extra",
                        "uncommitted",
                        "override",
                    )
                },
                mean_depth=avg(pairs, "depth"),
                before_loss=sum(r["viable"] * r["pair"] for r in data),
            )
        )
        for start, end in ((1, 5), (6, 8), (9, 10), (11, 16), (17, 24), (1, 24)):
            phase = [r for r in data if start <= r["step"] <= end]
            out["horizon"].append(
                dict(
                    arm=a,
                    start=start,
                    end=end,
                    n=len(phase),
                    **{
                        k: sum(r[k] for r in phase)
                        for k in (
                            "pair",
                            "full",
                            "lost",
                            "extra",
                            "uncommitted",
                            "limited",
                            "forecast",
                        )
                    },
                    viable=sum(r["viable"] for r in phase),
                    timely=sum(r["viable"] * r["pair"] for r in phase),
                    mean_depth=avg([r for r in phase if r["pair"]], "depth"),
                )
            )
        if a != "A":
            for short in (0, 1):
                items = [r for r in out["probes"] if r["arm"] == a and r["short"] == short]
                if items:
                    out["errors"].append(
                        dict(
                            arm=a,
                            short=short,
                            n=len(items),
                            raw=sum(abs(r["raw"]) for r in items) / len(items),
                            adjusted=sum(abs(r["adjusted"]) for r in items) / len(items),
                            improved=sum(
                                abs(r["adjusted"]) < abs(r["raw"]) - 1e-10 for r in items
                            ),
                        )
                    )
    off = {a: [r for r in out["offline"] if r["arm"] == a] for a in ARMS}
    for a in "CDE":
        for pair in (0, 1):
            pairs = [(x, y) for x, y in zip(off[a], off["B"], strict=True) if y["pair"] == pair]
            for state in (0, 1):
                subset = [(x, y) for x, y in pairs if x["pair"] == state]
                if not subset:
                    continue
                out["transitions"].append(
                    dict(
                        arm=a,
                        b_pair=pair,
                        new_pair=state,
                        n=len(subset),
                        **{
                            label + "_" + m: sum(r[j][m] for r in subset)
                            for j, label in enumerate(("new", "b"))
                            for m in ("hit", "safe", "paid", "full")
                        },
                        saved=sum(x["hit"] > y["hit"] for x, y in subset),
                        harmed=sum(x["hit"] < y["hit"] for x, y in subset),
                        regret_diff=sum(x["regret"] - y["regret"] for x, y in subset)
                        / len(subset),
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
    timing(folder, bool(pack))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--plain", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack, args.plain)

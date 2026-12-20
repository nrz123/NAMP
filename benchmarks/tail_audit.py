"""复核 R170 的动作、前缀、预算、含噪精确标签和配对差。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.tail_audit import (
    ARCHIVE,
    ARMS,
    CAP,
    CFG,
    NEW,
    WINDOW,
    checkpoint,
    command,
    eligible,
    read,
    rules,
    scores,
)
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, advance
from .learning import exact
from .return_trace import loss, optimal
from .root_audit import horizons


def inspect_probe(z, s, rows, base, expected):
    j = z["index"]
    assert expected == j and 0 <= z["cost"] <= CAP - base
    if j is None:
        assert z["status"] == "none" and z["cost"] == z["delta"] == 0
        return
    path = rows[j]["tail"]
    for h, a in enumerate(path["seq"], 1):
        s = advance(s, a)
        if ENV.event(s):
            break
    assert list(s) == z["arrived"]
    if list(s) != path["leaf"] or ENV.event(s) or s[2] >= ENV.limit:
        assert z["status"] == "mismatch" and z["cost"] == h and not z["delta"]
    elif z["status"] == "limit":
        assert z["cost"] == CAP - base and not z["delta"]
    else:
        assert z["status"] == "extended" and z["cost"] >= 45 + h
        assert 3 <= len(z["paths"]) <= 7 and all(len(v) == 3 for v in z["paths"])
        assert abs(z["delta"] - path["mass"] * ENV.gamma**h * z["leaf_score"]) < 1e-12


def evaluate(rows, log, arm, ref):
    z = log["probes"].get(arm)
    vals = scores(rows, arm, z)
    # 同一档有拟合动作时保留该方法下分数最高的候选。
    ids = [
        max((i for i, r in enumerate(rows) if r["cmd"] == cmd), key=vals.__getitem__)
        for cmd in CODES
    ]

    def err(i):
        r = rows[i]
        return r["q"] + (vals[i] - r["A"]) - ref[CODES.index(r["cmd"])]

    i = log["choices"][arm]
    cmd = rows[i]["cmd"]
    j = CODES.index(cmd)
    e = np.array([err(k) for k in ids])
    return dict(
        cmd=cmd,
        switch=int(cmd != rows[log["choices"]["A"]]["cmd"]),
        hit=optimal(ref, j),
        regret=loss(ref, j),
        over=max(err(i), 0.0),
        mae=abs(err(i)),
        bias=err(i),
        all_over=np.maximum(e, 0).mean(),
        all_mae=np.abs(e).mean(),
        all_bias=e.mean(),
        all_under=np.maximum(-e, 0).mean(),
        paid=log["base"] + (z["cost"] if z else 0),
    )


def diagnosis(log, s, q, late):
    """事后用精确表检查固定首档与固定整段前缀的差异。"""
    rows = log["rows"]
    d, r = (log["probes"][k] for k in "DR")
    base = log["choices"]["A"]
    picked = log["choices"]["D"]
    joint = log["base"] + d["cost"] + (r["cost"] if d["index"] != r["index"] else 0)
    assert joint <= CAP

    def idx(i):
        return CODES.index(rows[i]["cmd"])

    raw = d["index"]
    leaf_safe = first_safe = alt_safe = perfect = gap = None
    before = after = lost = witness = prefix = None
    if d["status"] == "extended":
        path = rows[raw]["tail"]
        leaf = tuple(path["leaf"])
        leaf_safe = int(None in late[leaf])
        first_safe = int(late[s][idx(raw)] is None)
        alt_safe = int(late[s][idx(picked)] is None)
        patch = dict(d, delta=path["mass"] * ENV.gamma ** len(path["seq"]) * max(q[leaf]))
        perfect = idx(int(np.argmax(scores(rows, "D", patch))))
        gap = d["leaf_score"] - max(q[leaf])
        before = rows[raw]["q"] - q[s][idx(raw)]
        after = before + d["delta"]
        if first_safe and not leaf_safe:
            x = s
            prefix = "/".join(map(str, path["seq"]))
            actions = []
            for cmd in path["seq"]:
                if late[x][CODES.index(cmd)] is not None:
                    lost = x[2] + 1
                    break
                actions.append(cmd)
                x = advance(x, cmd)
            assert actions and lost and None in late[x]
            while x[2] < ENV.limit:
                cmd = CODES[late[x].index(None)]
                actions.append(cmd)
                x = advance(x, cmd)
                assert not ENV.event(x)
            assert len(actions) == ENV.limit - s[2] and actions[0] == rows[raw]["cmd"]
            witness = "/".join(map(str, actions))
    return dict(
        x=s[0],
        y=s[1],
        status=d["status"],
        random_status=r["status"],
        joint_paid=joint,
        base=CODES[idx(base)],
        chosen=CODES[idx(picked)],
        first_safe=first_safe,
        first_lost_step=lost,
        prefix=prefix,
        safe_witness=witness,
        leaf_safe=leaf_safe,
        chosen_safe=alt_safe,
        leaf_gap=gap,
        prior_error=before,
        post_error=after,
        base_best=optimal(q[s], idx(base)),
        chosen_best=optimal(q[s], idx(picked)),
        value_change=q[s][idx(picked)] - q[s][idx(base)],
        perfect_leaf_cmd=CODES[perfect] if perfect is not None else None,
        perfect_leaf_hit=optimal(q[s], perfect) if perfect is not None else None,
        best_override=int(np.argmax(scores(rows, "A")) != base),
        top_d=int(np.argmax(scores(rows, "D", d)) != picked),
    )


def episode(out, r, q, late, plain):
    c, g, a = r["case"], r["stream"], r["arm"]
    tag = dict(case=c, stream=g, arm=a)
    if plain and a == "A":
        z = read(plain / f"{g}_{c}_A.json.gz")
        assert _digest(z) == _digest({k: r[k] for k in z})
    env = Buffer(c)
    steps = r["steps"]
    for t, (step, log) in enumerate(zip(steps, r["logs"], strict=True), 1):
        s = tuple(map(int, env.s))
        rows, choices, base = log["rows"], log["choices"], log["base"]
        assert tuple(x["cmd"] for x in rows[:5]) == CODES
        for x in rows:
            assert command(x["action"]) == x["cmd"]
            assert 0 <= x["u"] <= 1 and abs(x["u"] + x["closed"] + x["fail"] - 1) < 1e-9
            assert np.isfinite([x["q"], x["A"], x["depth"]]).all()
            assert (x["tail"] is not None) == (x["u"] > 0)
            if x["tail"]:
                y = x["tail"]
                assert y["seq"][0] == x["cmd"] and 0 < y["mass"] <= x["u"] + 1e-9
            for k, v in rules(
                x["q"], x["A"], x["depth"], x["u"], min(CFG.depth, env.limit - env.steps)
            ).items():
                assert abs(x[k] - v) < 1e-12
        obs = a == "A" and t in WINDOW
        assert set(choices) == set("ABCDR" if obs else "A" + a)
        assert set(log["probes"]) == set("DR" if obs else "D" if a == "D" else "")
        valid = eligible(rows)
        best = max(valid, key=lambda i: rows[i]["priority"], default=None)
        for key, z in log["probes"].items():
            expected = (
                best
                if key == "D" or not valid
                else int(np.random.default_rng([170, c, t - 1]).choice(valid))
            )
            inspect_probe(z, s, rows, base, expected)
            j = z["index"]
            if j is not None:
                x = rows[j]
                e = x["q"] - q[s][CODES.index(x["cmd"])]
                tail = x["tail"]
                extended = z["status"] == "extended"
                truth = max(q[tuple(tail["leaf"])]) if extended else None
                out["probes"].append(
                    dict(
                        **tag,
                        step=t,
                        method=key,
                        eligible=len(valid),
                        cmd=x["cmd"],
                        status=z["status"],
                        cost=z["cost"],
                        top=int(x["cmd"] == rows[choices["A"]]["cmd"]),
                        u=x["u"],
                        depth=x["depth"],
                        mass=tail["mass"],
                        length=len(tail["seq"]),
                        delta=z["delta"],
                        before=e,
                        after=e + z["delta"],
                        leaf=z.get("leaf_score"),
                        leaf_opt=truth,
                    )
                )
        if obs:
            out["diagnosis"].append(
                dict(case=c, stream=g, step=t, **diagnosis(log, s, q, late))
            )
            for key in "ABCDR":
                out["offline"].append(
                    dict(
                        case=c,
                        stream=g,
                        step=t,
                        arm=key,
                        eligible=len(valid),
                        **evaluate(rows, log, key, q[s]),
                    )
                )
            for x in rows[:5]:
                err = x["q"] - q[s][CODES.index(x["cmd"])]
                out["candidates"].append(
                    dict(
                        case=c,
                        stream=g,
                        step=t,
                        cmd=x["cmd"],
                        q=x["q"],
                        u=x["u"],
                        depth=x["depth"],
                        priority=x["priority"],
                        error=err,
                        over=max(0.0, err),
                    )
                )
        z = log["probes"].get("D", {}) if a == "D" else {}
        assert step["action"] == rows[choices[a]]["action"]
        assert 0 < base <= step["cost"] == base + z.get("cost", 0) <= CAP
        assert 3 <= len(step["paths"]) <= 7 and all(len(v) == 3 for v in step["paths"])
        out["trajectory"].append(
            dict(**tag, step=t, status=z.get("status", ""), **evaluate(rows, log, a, q[s]))
        )
        check_state(env, step)
        assert stage(env) == step["reward"]
    assert env.event(env.s) or env.steps == env.limit
    assert r["calls"] == sum(i["cost"] for i in steps)
    out["episodes"].append(
        dict(
            **tag,
            steps=len(steps),
            success=int(not env.event(env.s)),
            calls=r["calls"],
            per_step=r["calls"] / len(steps),
            peak=max(i["cost"] for i in steps),
            discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(steps, 1)),
        )
    )


def summarize(out):
    for group, arms, metrics in [
        ("episodes", ARMS, "success steps discounted calls per_step"),
        (
            "offline",
            "ABCDR",
            "hit regret over mae bias all_over all_mae all_bias all_under paid switch",
        ),
    ]:
        keys = metrics.split()
        runs = {a: [z for z in out[group] if z["arm"] == a] for a in arms}
        for a, data in runs.items():
            out[group + "_summary"].append(
                dict(arm=a, n=len(data), **{k: avg(data, k) for k in keys})
            )
        for a, b in [(a, "A") for a in arms[1:]] + ([("D", "R")] if group == "offline" else []):
            pairs = list(zip(runs[a], runs[b], strict=True))
            assert all(
                (x["case"], x["stream"], x.get("step"))
                == (y["case"], y["stream"], y.get("step"))
                for x, y in pairs
            )
            for k in keys:
                diff = [dict(case=x["case"], d=x[k] - y[k]) for x, y in pairs]
                d, lo, hi = interval(diff, lambda x: x["d"], list(NEW))
                p = (
                    sign_test([sum(x["d"] for x in diff if x["case"] == s) for s in NEW])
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
                        up=sum(x["d"] > 1e-10 for x in diff),
                        down=sum(x["d"] < -1e-10 for x in diff),
                        p=p,
                    )
                )


def audit(folder, pack, plain):
    out = defaultdict(list)
    folder.mkdir(exist_ok=True, parents=True)
    q = exact()
    late = horizons(ENV)[1]
    src = {g: _digest(read(checkpoint(g))) for g in "ab"}
    specs = [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 16):
        chunk = specs[i : i + 16]
        path = folder / f"batch_{i // 16:02}.json.gz"
        records = (
            [read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk] if pack else read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            assert (r["case"], r["stream"], r["arm"], r["source"]) == (c, g, a, src[g])
            if a == "A":
                base = r
            else:
                for x, y, u, v in zip(
                    base["logs"], r["logs"], base["steps"], r["steps"], strict=False
                ):
                    assert (
                        x["rows"] == y["rows"]
                        and x["base"] == y["base"]
                        and u["paths"] == v["paths"]
                    )
                    if u["action"] != v["action"]:
                        break
                    assert u["state"] == v["state"]
            episode(out, r, q, late, plain)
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

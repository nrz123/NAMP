"""R165 逐轨迹重放、五档精确比较和初态种子配对区间。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from math import fsum
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.failure_trace import ARCHIVE as PRIOR_AUDIT
from experiments.root_audit import (
    ARCHIVE,
    CASES,
    CFG,
    GROUPS,
    NEW,
    PRIOR,
    STEP,
    Buffer,
    checkpoint,
    command,
    read,
    target,
)
from namp.training import _digest, _save
from namp.trajectory import stage

from .endurance_inventory import action_index, survival
from .flight_trials import check_state, verify_csv
from .learning import exact
from .reliable_data import verify_main
from .return_trace import loss, nominal, optimal

EPS = 1e-10
MODES = ("actual", "representative", "free5", "single", "free", "focus")


def avg(rows, key):
    return mean(r[key] for r in rows)


def freshness(row):
    ages = row["ages"]
    assert all(t >= s >= 0 or t == s == -1 for t, s, m in ages)
    assert sum(m for _, _, m in ages) <= 1 + EPS
    known = sum(m for t, s, m in ages if t >= 0)
    return dict(
        known=known,
        age_mass=sum(t * m for t, s, m in ages if t > 0),
        fresh=sum(m for t, s, m in ages if t == 0),
        prior_step=sum(m for t, s, m in ages if s > 0),
        stale=sum(m for t, s, m in ages if t > 0),
        missing=sum(m for t, s, m in ages if t < 0),
    )


def outcome(c, prefix, steps):
    env = Buffer(c)
    for step in prefix:
        check_state(env, step)
    assert env.steps == STEP - 1
    for step in steps:
        check_state(env, step)
        assert stage(env) == step["reward"]
    assert env.event(env.s) or env.steps == env.limit
    return dict(
        ret=fsum(env.gamma**i * r["reward"] for i, r in enumerate(steps, 1)),
        safe=int(not env.event(env.s)),
        length=len(steps),
    )


def audit_case(out, record, tag, ref, nom, survive):
    c, g = tag["case"], tag["stream"]
    main, test = record["main"], record["test"]
    steps = main["steps"]
    assert (test is not None) == (len(steps) >= STEP)
    e = Buffer(c)
    verify_main(e, steps, main)
    out["episodes"].append(
        dict(
            **tag,
            steps=len(steps),
            arrived=int(bool(test)),
            success=int(not e.event(e.s)),
            calls=main["calls"],
            iterations=main["metrics"]["complete_iterations"],
            source=main["source"],
            digest=_digest(record),
        )
    )
    if c in CASES:
        assert _digest(main) == _digest(read(target(PRIOR, g, c))["main"])
    if test is None:
        return
    prefix = steps[: STEP - 1]
    state = tuple(prefix[-1]["state"])
    q = ref[state]
    risk = [1 - k / 5 ** (e.limit - STEP + 1) for k in survive[state]]
    free = test["free"]["logs"]
    base = test["base"]
    focus = [b["logs"] for b in test["independent"]]
    assert len(base) == len(steps[STEP - 1]["paths"]) and len(free) == 15
    assert len(focus) == 5 and all(len(b) == 3 for b in focus)
    if c in CASES:
        old = read(target(PRIOR_AUDIT, g, c))["trace"][STEP - 1]
        for x, y in zip(base, old, strict=True):
            np.testing.assert_allclose(
                [r["fail"] for r in x["rows"]], y["launch"], atol=EPS, rtol=0
            )
            np.testing.assert_allclose(
                [r["unknown"] for r in x["rows"]], y["launch_unknown"], atol=EPS, rtol=0
            )
            np.testing.assert_allclose(
                [freshness(r)["stale"] for r in x["rows"]],
                [v[0] for v in y["retained"]],
                atol=EPS,
                rtol=0,
            )
    for group, branch, logs in [
        ("base", -1, base),
        ("free", -1, free),
        *(("focus", j, b) for j, b in enumerate(focus)),
    ]:
        for it, x in enumerate(logs, 1):
            if group != "base":
                assert x["t"] == base[-1]["t"] + it
            assert (
                len(x["path"]) == 3
                and [r["action"] for r in x["rows"][:5]] == np.asarray(e.actions).tolist()
            )
            if branch >= 0:
                assert x["front"] == branch
            f = x["rows"][x["front"]]
            assert abs(f["kept"] + sum(z["mass"] for z in f["switches"]) - f["fail"]) < EPS
            label = dict(**tag, group=group, branch=branch, it=it, cmd=command(f["action"]))
            out["fronts"].append(
                dict(
                    **label,
                    fail=f["fail"],
                    kept=f["kept"],
                    first=f["first"],
                    change2=sum(z["mass"] for z in f["switches"] if z["layer"] == 2),
                    change3=sum(z["mass"] for z in f["switches"] if z["layer"] == 3),
                )
            )
            for z in f["switches"]:
                assert z["layer"] >= 2 and z["before"] != z["after"]
                out["switches"].append(
                    dict(**label, **{**z, "point": "/".join(map(str, z["point"]))})
                )
    last = base[-1]["rows"]
    executed = steps[STEP - 1]["action"]
    tables = dict(
        actual=[next(r for r in last if r["action"] == executed)],
        representative=last[:5],
        single=[b[0]["rows"][j] for j, b in enumerate(focus)],
        free5=free[4]["rows"][:5],
        free=free[-1]["rows"][:5],
        focus=[b[-1]["rows"][j] for j, b in enumerate(focus)],
    )
    choices = {
        k: action_index(e, max(rows, key=lambda x: x["score"])["action"])
        for k, rows in tables.items()
    }
    assert test["choices"] == [choices["focus"], choices["free"]]
    assert set(test["runs"]) == {str(j) for j in test["choices"]}
    for mode in MODES:
        j = choices[mode]
        fields = dict(**tag, mode=mode)
        for r in tables[mode]:
            a = action_index(e, r["action"])
            assert 0 <= r["fail"] + r["unknown"] <= 1 + EPS
            out["actions"].append(
                dict(
                    **fields,
                    cmd=command(r["action"]),
                    selected=int(a == j),
                    exact=q[a],
                    optimal=optimal(q, a),
                    risk=risk[a],
                    q=r["q"],
                    score=r["score"],
                    first=r["first"],
                    depth=r["depth"],
                    fail=r["fail"],
                    unknown=r["unknown"],
                    **freshness(r),
                )
            )
        result = dict(ret=None, length=None, safe=None, calls=None)
        if mode == "actual":
            result.update(outcome(c, prefix, steps[STEP - 1 :]), calls=0)
        elif mode in ("focus", "free"):
            run = test["runs"][str(j)]
            assert run["steps"][0]["action"] == np.asarray(e.actions[j]).tolist()
            result.update(
                outcome(c, prefix, run["steps"]),
                calls=test["free"]["calls"]
                if mode == "free"
                else sum(b["calls"] for b in test["independent"]),
            )
            if executed == np.asarray(e.actions[j]).tolist():
                assert run["steps"] == [
                    {k: r[k] for k in ("state", "reward", "action")} for r in steps[STEP - 1 :]
                ]
        out["decisions"].append(
            dict(
                **fields,
                x=int(state[0]),
                y=int(state[1]),
                cmd=command(e.actions[j]),
                best=command(e.actions[int(np.argmax(q))]),
                hit=optimal(q, j),
                loss=loss(q, j),
                nom_loss=loss(nom[state], j),
                risk=risk[j],
                **result,
            )
        )


def interval(values, seeds, draws):
    pairs = np.array(
        [[fsum(v for c, v in values if c == s), sum(c == s for c, v in values)] for s in seeds]
    )
    totals = pairs[draws].sum(axis=1)
    totals = totals[totals[:, 1] > 0]
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])


def revisit(out, split):
    """固定原执行档，对同一档代表动作比较两种补算，另列发生误选和高风险的子集。"""
    cmds = {
        (r["stream"], r["case"]): r["cmd"]
        for r in out["decisions"]
        if r["split"] == split and r["mode"] == "actual"
    }
    for mode in ("representative", "free", "focus"):
        rows = [
            r
            for r in out["actions"]
            if r["split"] == split
            and r["mode"] == mode
            and r["cmd"] == cmds[r["stream"], r["case"]]
        ]
        assert len(rows) == len(cmds)
        for label, subset in [
            ("all", rows),
            ("wrong", [r for r in rows if not r["optimal"]]),
            ("risk50_wrong", [r for r in rows if not r["optimal"] and r["risk"] >= 0.5]),
        ]:
            if not subset:
                continue
            out["revisit"].append(
                dict(
                    split=split,
                    mode=mode,
                    subset=label,
                    n=len(subset),
                    touch=sum(r["fail"] > EPS for r in subset),
                    stale_all=sum(r["stale"] >= 1 - EPS for r in subset),
                    first_step=sum(r["first"] == 1 for r in subset),
                    still_selected=sum(r["selected"] for r in subset),
                    risk=avg(subset, "risk"),
                    fail=avg(subset, "fail"),
                    mean_q=avg(subset, "q"),
                    exact=avg(subset, "exact"),
                    bias=avg(subset, "q") - avg(subset, "exact"),
                )
            )


def summarize(out):
    for split, seeds in [("old", CASES), ("new", NEW)]:
        revisit(out, split)

        def select(name, key, group):
            return [r for r in out[name] if r["split"] == split and r[key] == group]

        by = {mode: select("decisions", "mode", mode) for mode in MODES}
        for mode, rows in by.items():
            label = dict(split=split, mode=mode, n=len(rows))
            out["results"].append(
                dict(
                    **label,
                    hits=sum(r["hit"] for r in rows),
                    **{
                        k: avg(rows, k) if rows[0][k] is not None else None
                        for k in ("loss", "nom_loss", "risk", "ret", "length", "calls")
                    },
                    safe=sum(r["safe"] for r in rows) if rows[0]["safe"] is not None else None,
                )
            )
            acts = select("actions", "mode", mode)
            for view in ("all", "selected", "high_risk"):
                a = [
                    r
                    for r in acts
                    if view == "all"
                    or (r["selected"] if view == "selected" else r["risk"] >= 0.5)
                ]
                if not a:
                    continue
                mass = sum(r["known"] for r in a)
                first = [r["first"] for r in a if r["first"]]
                out["coverage"].append(
                    dict(
                        split=split,
                        mode=mode,
                        view=view,
                        n=len(a),
                        touch=sum(r["fail"] > EPS for r in a),
                        first_step=sum(r["first"] == 1 for r in a),
                        unknown_count=len(first),
                        mean_first=mean(first) if first else None,
                        stale_all=sum(r["stale"] >= 1 - EPS for r in a),
                        age=sum(r["age_mass"] for r in a) / mass if mass else None,
                        **{
                            k: avg(a, k)
                            for k in (
                                "risk",
                                "fail",
                                "fresh",
                                "stale",
                                "prior_step",
                                "missing",
                                "unknown",
                            )
                        },
                    )
                )
        for group in ("base", "free", "focus"):
            fs = select("fronts", "group", group)
            out["paths"].append(
                dict(
                    split=split,
                    group=group,
                    n=len(fs),
                    touch=sum(r["fail"] > EPS for r in fs),
                    **{
                        k: sum(r[k] for r in fs) for k in ("fail", "kept", "change2", "change3")
                    },
                )
            )
        draws = np.random.default_rng(165).integers(len(seeds), size=(10000, len(seeds)))
        for left, right in [
            ("focus", "free"),
            ("focus", "actual"),
            ("focus", "representative"),
            ("single", "free5"),
        ]:
            pairs = list(zip(by[left], by[right], strict=True))
            assert all((a["case"], a["stream"]) == (b["case"], b["stream"]) for a, b in pairs)
            for key in ("loss", "hit", "ret", "safe", "calls"):
                if any(a[key] is None or b[key] is None for a, b in pairs):
                    continue
                values = [(a["case"], a[key] - b[key]) for a, b in pairs]
                lo, hi = interval(values, seeds, draws)
                out["contrasts"].append(
                    dict(
                        split=split,
                        left=left,
                        right=right,
                        metric=key,
                        n=len(values),
                        changed=sum(a["cmd"] != b["cmd"] for a, b in pairs),
                        delta=mean(v for c, v in values),
                        low=lo,
                        high=hi,
                        positive=sum(v > EPS for c, v in values),
                        negative=sum(v < -EPS for c, v in values),
                    )
                )


def horizons(env):
    """精确连续初态上，名义动力学最早可能失败与最晚可拖延到的失败步数。
    若能安全度过剩余时域，最晚列为 None。最早列同样用 None 表示没有可达的失败。"""
    first, last = {}, {}
    X, Y = env.bounds
    for t in reversed(range(env.limit)):
        for x in range(-X, X + 1):
            for y in range(-Y, Y + 1):
                early = []
                late = []
                for (u,) in env.actions:
                    s = (*env.advance(x, y, t, u, 0), t + 1)
                    if env.event(s):
                        early.append(1)
                        late.append(1)
                    elif t + 1 == env.limit:
                        early.append(None)
                        late.append(None)
                    else:
                        f = [a for a in first[s] if a is not None]
                        early.append(1 + min(f) if f else None)
                        late.append(None if None in last[s] else 1 + max(last[s]))
                first[x, y, t] = early
                last[x, y, t] = late
    return first, last


def delay_report(out):
    env = Buffer(0)
    first, last = horizons(env)
    states = {(r["case"], r["stream"]): r for r in out["decisions"] if r["mode"] == "actual"}
    for r in out["actions"]:
        if r["mode"] != "focus":
            continue
        d = states[r["case"], r["stream"]]
        if r["cmd"] != d["cmd"]:
            continue
        state = (d["x"], d["y"], STEP - 1)
        j = action_index(env, [r["cmd"] / 2])
        f, latest = first[state][j], last[state][j]
        out["horizon"].append(
            dict(
                split=r["split"],
                case=r["case"],
                stream=r["stream"],
                **{
                    k: r[k]
                    for k in ("cmd", "optimal", "risk", "first", "depth", "fail", "q", "exact")
                },
                earliest=f,
                latest=latest,
                nominal_forced=int(latest is not None),
                short=int(f is not None and r["depth"] < f),
                early_exit=int(f is not None and 0 < r["first"] < f),
            )
        )


def audit(folder, pack):
    out = defaultdict(list)
    assert asdict(CFG) == read(PRIOR / "config.json.gz")
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    ref, nom, safe = exact(), nominal(), survival()
    folder.mkdir(exist_ok=True, parents=True)
    for g, c in GROUPS:
        r = read(target(pack or folder, g, c))
        assert (r["main"]["case"], r["main"]["stream"], r["main"]["source"]) == (
            c,
            g,
            sources[g],
        )
        audit_case(
            out, r, dict(split="old" if c in CASES else "new", stream=g, case=c), ref, nom, safe
        )
        if pack:
            _save(target(folder, g, c), r)
    summarize(out)
    delay_report(out)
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    audit(args.folder, args.pack)

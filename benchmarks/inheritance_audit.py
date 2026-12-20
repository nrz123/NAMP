"""独立回放 R168，分别核对图外概率、持久值、排序和真实回报。"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.inheritance_audit import (
    ARCHIVE,
    ARMS,
    CAP,
    CFG,
    NEW,
    OLD,
    PRIOR,
    STEP,
    WATCH,
    checkpoint,
    command,
    previous,
    read,
)
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, tables
from .learning import exact
from .return_trace import loss, optimal

EPS = 1e-9


def inspect(row, t, it, book):
    mass = Counter()
    for part, w, kind, k, date, v in row["edges"]:
        assert 0 < w <= 1 and part in (0, 1)
        mass[part] += w
        if kind == "event":
            continue
        assert (v is None) == (date is None)
        if kind == "unknown":
            mass["outside", part] += w
        if date is None:
            mass["missing", part] += w
            continue
        st, epoch = date
        assert 0 < st <= t and (st < t or 0 < epoch <= it)
        addr = (tuple(k), st, epoch)
        assert v == book.setdefault(addr, v)
        category = "previous" if st < t else "earlier" if epoch < it else "fresh"
        mass[category, part] += w
        if kind == "unknown":
            assert category != "fresh"
            mass["cached", part] += w
            mass["contribution"] += 0.5 * ENV.gamma * w * v
    assert max(abs(1 - mass[j]) for j in (0, 1)) < EPS
    assert abs(mass["missing", 0] - row["missing"]) < EPS
    assert (
        abs(
            row["score"]
            - (row["q"] - ENV.gamma * row["missing"] - CFG.risk_weight * row["std"])
        )
        < EPS
    )
    assert -EPS <= sum(row["fail"]) <= row["undiscount"] + EPS
    assert 0 <= row["hit"] <= 1 and row["hit"] + row["unknown"] <= 1 + EPS
    return dict(
        outside=mass["outside", 0],
        cached=mass["cached", 0],
        earlier=mass["earlier", 0],
        previous=mass["previous", 0],
        fresh=mass["fresh", 0],
        missing=mass["missing", 0],
        validation_missing=mass["missing", 1],
        outside_q=mass["contribution"],
    )


def arg(rows, k):
    return max(range(len(rows)), key=lambda i: rows[i][k])


def option(row, data):
    # 固定标准差与候选，只改变一项评分。两组缺值补扣按各自权重计算。
    return dict(
        cmd=command(row["action"]),
        action=row["action"][0],
        **data,
        depth=row["depth"],
        hit=row["hit"],
        unknown=row["unknown"],
        prior=row["prior"],
        backup=row["backup"],
        q=row["q"],
        fail=sum(row["fail"]),
        coarse=sum(row["fail"][1:]),
        std=row["std"],
        score=row["score"],
        unmixed=row["score"] + row["unmixed"] - row["q"],
        both=row["score"] + ENV.gamma * 0.5 * (data["missing"] - data["validation_missing"]),
        no_cache=row["score"] - data["outside_q"] - ENV.gamma * data["cached"],
    )


def analyze(out, tag, z, ref, handoff, book):
    t = z["step"]
    s = tuple(z["state"])
    assert t == s[2] + 1 and t in WATCH
    q = ref[s]
    _, late, safe = tables()
    final = command(z["action"])
    j = CODES.index(final)
    logs = z["logs"]
    rounds = []
    assert 3 <= len(logs) <= 7
    for it, entry in enumerate(logs, 1):
        assert len(entry["path"]) == 3
        rows = [option(r, inspect(r, t, it, book)) for r in entry["rows"]]
        assert [r["cmd"] for r in rows[:5]] == list(CODES)
        f = entry["forward"]
        front = rows[f]
        target = entry["target"]
        if target is not None:
            assert entry["rows"][f]["action"] == target
        stages = {
            k: rows[arg(rows, k)]["cmd"]
            for k in ("prior", "backup", "q", "score", "unmixed", "both", "no_cache")
        }
        rounds.append((rows, f, stages))
        out["rounds"].append(
            dict(
                **tag,
                step=t,
                it=it,
                forward=front["cmd"],
                forced=int(target is not None),
                contact=front["hit"],
                chosen=final,
                chosen_hit=rows[j]["hit"],
                chosen_Q=rows[j]["q"],
                chosen_score=rows[j]["score"],
                **stages,
            )
        )
    rows, f, stages = rounds[-1]
    ix = next(i for i, r in enumerate(rows) if r["action"] == z["action"][0])
    x = rows[ix]
    for i, r in enumerate(rows):
        out["candidates"].append(dict(**tag, step=t, index=i, chosen=int(i == ix), **r))
    seen = [(it, rs[k]) for it, (rs, k, _) in enumerate(rounds, 1) if rs[k]["cmd"] == final]
    last, prev = seen[-1] if seen else (None, None)
    changed = int(rows[f]["cmd"] != final)
    outside = int(changed and x["outside"] >= 1 - EPS)
    max_hit = max((r["hit"] for _, r in seen), default=None)
    flips = [
        it
        for it, (_, _, v) in enumerate(rounds, 1)
        if v["score"] == final and (it == 1 or rounds[it - 2][2]["score"] != final)
    ]
    risk = 1 - safe[s][j] / 5 ** (ENV.limit - s[2])
    if tag["case"] in OLD:
        h = handoff[tag["case"], tag["stream"], tag["arm"]]
        assert (final, changed, len(seen), rows[j]["depth"]) == tuple(
            int(h[k]) for k in ("final", "changed", "represented", "depth")
        )
        assert abs(float(h["unknown"]) - rows[j]["unknown"]) < EPS
    record = dict(
        **tag,
        step=t,
        x=s[0],
        y=s[1],
        cost=z["cost"],
        n=len(logs),
        forward=rows[f]["cmd"],
        final=final,
        fitted=int(ix >= 5),
        changed=changed,
        all_out=outside,
        full=int(x["cached"] >= 1 - EPS),
        seen=len(seen),
        last=last,
        last_hit=prev["hit"] if prev else None,
        ever=int(bool(max_hit)),
        last_fail=prev["fail"] if prev else None,
        last_q=prev["q"] if prev else None,
        last_score=prev["score"] if prev else None,
        entry=flips[-1] if flips else None,
        prior_winner=stages["prior"],
        backup_winner=stages["backup"],
        q_winner=stages["q"],
        score_winner=stages["score"],
        risk=risk,
        doomed=int(late[s][j] is not None),
        optimal=optimal(q, j),
        loss=loss(q, j),
        over=x["q"] - q[j],
        score_gap=x["score"] - q[j],
        lift=x["score"] - x["unmixed"],
        **x,
    )
    for k in ("unmixed", "both", "no_cache"):
        idx = CODES.index(stages[k])
        record[k + "_winner"] = stages[k]
        record[k + "_switch"] = int(stages[k] != stages["score"])
        record[k + "_delta"] = loss(q, idx) - loss(q, CODES.index(stages["score"]))
    out["decisions"].append(record)


def check(out, r, ref, handoff, source, plain):
    c, g, a = r["case"], r["stream"], r["arm"]
    tag = dict(case=c, stream=g, arm=a)
    env = Buffer(c)
    book = {}
    if c in OLD:
        prefix = previous(g, c)["main"]["steps"]
        assert r.get("skipped", False) == (len(prefix) < STEP)
        if r.get("skipped"):
            return
        for step in prefix[: STEP - 1]:
            check_state(env, step)
        assert len(r["audits"]) == 1 and not r["steps"]
        z = r["audits"][0]
        assert z["state"] == env.s.tolist() and z["cost"] == r["calls"] <= CAP
        analyze(out, tag, z, ref, handoff, book)
    else:
        if plain:
            base = read(plain / f"{g}_{c}_{a}.json.gz")
            assert _digest(base) == _digest({k: r[k] for k in base})
        steps = r["steps"]
        assert r["calls"] == sum(i["cost"] for i in steps)
        by = {z["step"]: z for z in r["audits"]}
        assert list(by) == [k for k in WATCH if k <= len(steps)]
        for t, step in enumerate(steps, 1):
            assert 0 <= step["cost"] <= CAP and 3 <= len(step["paths"]) <= 7
            if t in WATCH:
                z = by[t]
                assert z["state"] == env.s.tolist() and z["action"] == step["action"]
                assert (
                    z["cost"] == step["cost"]
                    and [i["path"] for i in z["logs"]] == step["paths"]
                )
                analyze(out, tag, z, ref, handoff, book)
            check_state(env, step)
            assert stage(env) == step["reward"]
        assert env.event(env.s) or env.steps == env.limit
        out["episodes"].append(
            dict(
                **tag,
                success=int(not env.event(env.s)),
                steps=env.steps,
                iterations=sum(len(i["paths"]) for i in steps),
                calls=r["calls"],
                per_step=r["calls"] / env.steps,
                peak=max(i["cost"] for i in steps),
                discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(steps, 1)),
            )
        )
    assert r["source"] == source


def summarize(out):
    ep = out["episodes"]
    for k in ("success", "steps", "discounted", "per_step", "calls"):
        ar, cr = ([r for r in ep if r["arm"] == a] for a in ARMS)
        assert [(r["case"], r["stream"]) for r in ar] == [(r["case"], r["stream"]) for r in cr]
        paired = [dict(case=r["case"], diff=v[k] - r[k]) for r, v in zip(ar, cr, strict=True)]
        d, low, h = interval(paired, lambda r: r["diff"], list(NEW))
        p = (
            sign_test([sum(z["diff"] for z in paired if z["case"] == c) for c in NEW])
            if k == "success"
            else None
        )
        out["paired"].append(
            dict(metric=k, A=avg(ar, k), C=avg(cr, k), delta=d, low=low, high=h, p=p)
        )
    for label, seeds in [("matched", OLD), ("new", NEW)]:
        for a in ARMS:
            samples = [r for r in out["decisions"] if r["case"] in seeds and r["arm"] == a]
            for selection, rows in [
                ("all", samples),
                ("exit", [r for r in samples if r["all_out"]]),
            ]:
                counts = {
                    k: sum(r[k] for r in rows)
                    for k in (
                        "changed",
                        "all_out",
                        "full",
                        "fitted",
                        "ever",
                        "optimal",
                        "doomed",
                        "unmixed_switch",
                        "both_switch",
                        "no_cache_switch",
                    )
                }
                means = {
                    k: avg(rows, k)
                    for k in (
                        "loss",
                        "over",
                        "score_gap",
                        "outside_q",
                        "missing",
                        "validation_missing",
                        "risk",
                        "fail",
                        "coarse",
                        "lift",
                        "unmixed_delta",
                        "both_delta",
                        "no_cache_delta",
                    )
                }
                out["summary"].append(
                    dict(
                        group=label,
                        arm=a,
                        subset=selection,
                        count=len(rows),
                        **counts,
                        same_decision=sum(r["earlier"] >= 1 - EPS for r in rows),
                        older_step=sum(r["previous"] >= 1 - EPS for r in rows),
                        covered_before=sum(bool(r["seen"]) for r in rows),
                        last_contact=sum(bool(r["last_hit"]) for r in rows),
                        positive_fail=sum(r["fail"] > EPS for r in rows),
                        **means,
                    )
                )


def audit(folder, pack, plain):
    folder.mkdir(exist_ok=True, parents=True)
    ref = exact()
    out = defaultdict(list)
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    with (PRIOR / "handoff.csv").open() as f:
        handoff = {(int(r["case"]), r["stream"], r["arm"]): r for r in csv.DictReader(f)}
    specs = [(g, c, a) for c in (*OLD, *NEW) for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 16):
        batch = specs[i : i + 16]
        path = folder / f"batch_{i // 16:02}.json.gz"
        records = (
            [read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in batch] if pack else read(path)
        )
        for (g, c, a), r in zip(batch, records, strict=True):
            assert (r["stream"], r["case"], r["arm"]) == (g, c, a)
            check(out, r, ref, handoff, sources[g], plain)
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

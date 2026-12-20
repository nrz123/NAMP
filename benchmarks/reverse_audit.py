"""R169 独立检查逆向行为、格内共享及首次不可恢复动作。"""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.inheritance_audit import CAP, CFG, WATCH, checkpoint, command, read
from experiments.reverse_audit import ARCHIVE, ARMS, NEW, PRIOR, old_cases
from namp.coordinates import FineFrame
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, advance, snap, tables
from .learning import exact
from .return_trace import nominal

EPS = 1e-9


def csvrows(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def reference():
    return nominal(), exact(), *tables()[1:]


@lru_cache(None)
def viable(tape):
    # 从最后一步向前枚举固定扰动下存在安全后缀的调档量。
    legal = {}
    for t in reversed(range(ENV.limit)):
        for x in range(-12, 13):
            for y in range(-4, 5):
                s = (x, y, t)
                choices = []
                for a in CODES:
                    z = advance(s, a, tape[t])
                    if not ENV.event(z) and (t + 1 == ENV.limit or z in legal):
                        choices.append(a)
                if choices:
                    legal[s] = tuple(choices)
    return legal


def witness(s, tape):
    path = []
    _, q, _, survive = reference()
    while s[2] < ENV.limit:
        a = max(
            viable(tape)[s], key=lambda a: (survive[s][CODES.index(a)], q[s][CODES.index(a)])
        )
        path.append(a)
        s = advance(s, a, tape[s[2]])
        assert not ENV.event(s)
    return path


def episode(out, tag, r, plain):
    c = tag["case"]
    if plain:
        z = read(plain / f"{tag['stream']}_{c}_{tag['arm']}.json.gz")
        assert _digest(z) == _digest({k: r[k] for k in z})
    env = Buffer(c)
    tape = tuple(map(int, env.noise))
    legal = viable(tape)
    nom, q, late, safe = reference()
    assert tuple(env.s) in legal
    items = {z["step"]: z for z in r["items"]}
    assert list(items) == [t for t in WATCH if t <= len(r["steps"])]
    first = {}
    for t, row in enumerate(r["steps"], 1):
        s = tuple(map(int, env.s))
        a = command(row["action"])
        j = CODES.index(a)
        assert (
            0 <= row["cost"] <= CAP
            and 3 <= len(row["paths"]) <= 7
            and all(len(v) == 3 for v in row["paths"])
        )
        if t in WATCH:
            z = items[t]
            assert (
                z["state"] == env.s.tolist()
                and z["action"] == row["action"]
                and z["cost"] == row["cost"]
                and z["n"] == len(row["paths"])
            )
        check_state(env, row)
        z = tuple(map(int, env.s))
        assert z == advance(s, a, tape[t - 1]) and stage(env) == row["reward"]
        terminal = bool(env.event(z))
        live = not terminal and (t == env.limit or None in late[z])
        possible = not terminal and (t == env.limit or max(safe[z]) > 0)
        fixed = s in legal and a not in legal[s]
        if fixed:
            assert "tape" not in first
            path = witness(s, tape)
            assert path[0] != a and len(path) + t == ENV.limit + 1
            first.update(
                tape=t,
                cmd=a,
                x=s[0],
                y=s[1],
                noise=tape[t - 1],
                alternative=path[0],
                witness="/".join(map(str, path)),
            )
        if "nominal" not in first and None in late[s] and not live:
            first.update(nominal=t, nom_cause="action" if late[s][j] is not None else "shock")
        if "zero" not in first and max(safe[s]) and not possible:
            first.update(zero=t, zero_cause="action" if not safe[s][j] else "shock")
        if "bad" not in first and None in late[s] and late[s][j] is not None:
            first["bad"] = t
        out["timeline"].append(
            dict(
                **tag,
                step=t,
                x=s[0],
                y=s[1],
                cmd=a,
                shock=tape[t - 1],
                cost=row["cost"],
                nominal=int(None in late[s]),
                cmd_safe=int(late[s][j] is None),
                after_safe=int(live),
                survive=safe[s][j] / 5 ** (ENV.limit - s[2]),
                best=max(safe[s]) / 5 ** (ENV.limit - s[2]),
                tape_possible=int(s in legal),
                tape_lost=int(fixed),
                loss=max(q[s]) - q[s][j],
            )
        )
    success = int(not env.event(env.s))
    assert (not success or env.steps == env.limit) and (("tape" in first) == (not success))
    assert r["calls"] == sum(i["cost"] for i in r["steps"])
    if not success:
        assert first["tape"] <= first["zero"] <= env.steps
    d = {
        k: first.get(k)
        for k in (
            "tape",
            "cmd",
            "x",
            "y",
            "noise",
            "alternative",
            "witness",
            "nominal",
            "nom_cause",
            "zero",
            "zero_cause",
            "bad",
        )
    }
    out["episodes"].append(
        dict(
            **tag,
            success=success,
            steps=env.steps,
            calls=r["calls"],
            per_step=r["calls"] / env.steps,
            iterations=sum(len(i["paths"]) for i in r["steps"]),
            discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(r["steps"], 1)),
            **d,
        )
    )


@lru_cache(None)
def cells(h, origin, t):
    frame = FineFrame(h, origin)
    groups = defaultdict(list)
    for x in range(-12, 13):
        for y in range(-4, 5):
            s = (x, y, t)
            groups[snap(frame, s)].append(s)
    return groups


def candidate(r, s, states, frame, arm):
    nom, q, late, safe = reference()
    a = command([r["action"]])
    j = CODES.index(a)
    y = advance(s, a)
    reward, cost, failure, old, parent = r["parts"]
    assert abs(sum(r["parts"]) - r["q"]) < EPS
    assert abs(r["q"] - CFG.risk_weight * r["std"] - r["score"]) < EPS
    assert abs(sum(z[1] * z[2] for z in r["writers"]) - old) < EPS
    assert cost <= EPS and failure <= EPS
    diff = 0.0
    writer = None
    for point, w, v, t, it, src in r["writers"]:
        if arm == "A":
            assert src is None
            continue
        src = tuple(src)
        assert snap(frame, src) == tuple(point)
        if tuple(point) != snap(frame, y):
            continue
        assert not ENV.event(y) and writer is None and src[2] == y[2]
        writer = (src, w, v, t, it)
        diff = w * (max(nom[y]) - max(nom[src]))
    prior = writer[0] if writer else None
    changed = int(bool(prior and prior != y))
    truths = [nom[k][j] for k in states]
    return dict(
        cmd=a,
        possible=int(late[s][j] is None),
        survival=safe[s][j] / 5 ** (ENV.limit - s[2]),
        nominal=nom[s][j],
        expected=q[s][j],
        q=r["q"],
        score=r["score"],
        std=r["std"],
        missing=r["missing"],
        reward=reward,
        cost=cost,
        failure=failure,
        old=old,
        parent=parent,
        over=r["q"] - nom[s][j],
        over_noise=r["q"] - q[s][j],
        cell_n=len(states),
        cell_gap=mean(truths) - nom[s][j],
        spread=max(truths) - min(truths),
        mixed=int(len({late[k][j] is None for k in states}) > 1),
        target_x=y[0],
        target_y=y[1],
        writer=int(bool(writer)),
        different=changed,
        src_x=prior[0] if prior else None,
        src_y=prior[1] if prior else None,
        writer_step=writer[3] if writer else None,
        writer_it=writer[4] if writer else None,
        writer_value=writer[2] if writer else None,
        weight=writer[1] if writer else None,
        safer_writer=int(bool(prior and None in late[prior] and None not in late[y])),
        correction=diff,
        adjusted=r["score"] + diff,
        without_old=r["score"] - old,
        without_parent=r["score"] - parent,
        missing_guard=r["score"] - ENV.gamma * r["missing"],
    )


def analyze(out, r, tag, z, probe):
    s = advance(tuple(z["state"]), command(z["action"]))
    h, origin = tuple(r["h"]), tuple(r["origin"])
    frame = FineFrame(h, origin)
    node = next((v for v in z["nodes"] if tuple(v["point"]) == snap(frame, s)), None)
    base = dict(**tag, step=z["step"], it=z["it"], hit=z["hit"])
    reason = (
        "no_forward"
        if not z["it"]
        else "terminal"
        if ENV.event(s)
        else "not_expanded"
        if node is None
        else "ok"
    )
    out["coverage"].append(dict(**base, status=reason))
    if reason != "ok":
        assert tag["case"] in NEW
        return
    if tag["arm"] == "C":
        assert tuple(node["source"]) == s
    states = cells(h, origin, s[2])[snap(frame, s)]
    assert s in states
    rs = [candidate(row, s, states, frame, r["arm"]) for row in node["rows"]]
    assert [v["cmd"] for v in rs[:5]] == list(CODES)
    choice = node["pick"]

    def winner(k):
        return max(range(len(rs)), key=lambda i: rs[i][k])

    assert winner("score") == choice
    selected = rs[choice]
    possible = [i for i, v in enumerate(rs) if v["possible"]]
    best = max(possible, key=lambda i: rs[i]["score"]) if possible else None
    group = "doomed" if best is None else "safe" if selected["possible"] else "error"
    changes = {}
    for stage_name in (
        "q",
        "adjusted",
        "without_old",
        "without_parent",
        "missing_guard",
        "nominal",
    ):
        v = rs[winner(stage_name)]
        changes[stage_name + "_safe"] = v["possible"]
        changes[stage_name + "_cmd"] = v["cmd"]
    gap = {}
    for k in (
        "q",
        "score",
        "reward",
        "cost",
        "failure",
        "old",
        "parent",
        "std",
        "missing",
        "nominal",
        "survival",
        "over",
    ):
        gap["gap_" + k] = selected[k] - rs[best][k] if best is not None else None
    for i, v in enumerate(rs):
        out["actions"].append(
            dict(
                **base, idx=i, selected=int(i == choice), forward=int(i == node["forward"]), **v
            )
        )
        if tag["case"] not in NEW:
            saved = probe[tag["case"], tag["stream"], i]
            assert int(saved["it"]) == z["it"] and int(saved["selected"]) == int(i == choice)
            assert all(
                abs(float(saved[k]) - v[k]) < EPS
                for k in ("cmd", "score", "std", "q", "missing", "possible", "survival")
            )
    out["nodes"].append(
        dict(
            **base,
            x=s[0],
            y=s[1],
            category=group,
            forward=rs[node["forward"]]["cmd"],
            switched=int(selected["cmd"] != rs[node["forward"]]["cmd"]),
            safe_cmd=rs[best]["cmd"] if best is not None else None,
            all_positive=int(all(v["q"] > 0 for v in rs)),
            **selected,
            **gap,
            **changes,
        )
    )


def summary(out):
    for group, arm in [("R168", "C"), ("new", "A"), ("new", "C")]:
        for cat in ("all", "doomed", "error", "safe"):
            rows = [
                r
                for r in out["nodes"]
                if r["group"] == group
                and r["arm"] == arm
                and (cat == "all" or cat == r["category"])
            ]
            counts = {
                k: sum(r[k] for r in rows)
                for k in (
                    "switched",
                    "all_positive",
                    "mixed",
                    "writer",
                    "different",
                    "safer_writer",
                    "q_safe",
                    "adjusted_safe",
                    "without_old_safe",
                    "without_parent_safe",
                    "missing_guard_safe",
                    "nominal_safe",
                )
            }
            means = {
                k: avg(rows, k)
                for k in (
                    "nominal",
                    "expected",
                    "q",
                    "score",
                    "reward",
                    "cost",
                    "failure",
                    "old",
                    "parent",
                    "over",
                    "over_noise",
                    "cell_gap",
                    "correction",
                    "gap_score",
                    "gap_q",
                    "gap_survival",
                    "gap_old",
                    "gap_parent",
                    "gap_reward",
                    "gap_cost",
                    "gap_failure",
                    "gap_std",
                )
            }
            out["summary"].append(
                dict(
                    group=group,
                    arm=arm,
                    category=cat,
                    count=len(rows),
                    positive=sum(r["q"] > 0 for r in rows),
                    positive_score=sum(r["score"] > 0 for r in rows),
                    **counts,
                    **means,
                )
            )
    for k in ("success", "steps", "discounted", "per_step", "calls"):
        ar, cr = ([r for r in out["episodes"] if r["arm"] == a] for a in ARMS)
        assert [(r["case"], r["stream"]) for r in ar] == [(r["case"], r["stream"]) for r in cr]
        paired = [dict(case=r["case"], diff=v[k] - r[k]) for r, v in zip(ar, cr, strict=True)]
        d, low, hi = interval(paired, lambda r: r["diff"], list(NEW))
        p = (
            sign_test([sum(z["diff"] for z in paired if z["case"] == c) for c in NEW])
            if k == "success"
            else None
        )
        out["paired"].append(
            dict(metric=k, A=avg(ar, k), C=avg(cr, k), delta=d, low=low, high=hi, p=p)
        )


def audit(folder, pack, plain):
    folder.mkdir(exist_ok=True, parents=True)
    out = defaultdict(list)
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    probe = {(int(r["case"]), r["stream"], int(r["j"])): r for r in csvrows(PRIOR, "probe")}
    specs = [(g, c, a) for c in NEW for g in "ab" for a in ARMS]
    for i in range(9):
        chunk = specs[i * 16 : i * 16 + 16] if i < 8 else old_cases()
        path = folder / f"batch_{i:02}.json.gz"
        records = (
            [read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk] if pack else read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            tag = dict(group="new" if c in NEW else "R168", case=c, stream=g, arm=a)
            assert r["source"] == sources[g] and (r["case"], r["stream"], r["arm"]) == (c, g, a)
            if c in NEW:
                episode(out, tag, r, plain)
            for z in r["items"]:
                analyze(out, r, tag, z, probe)
        if pack:
            _save(path, records)
    summary(out)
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

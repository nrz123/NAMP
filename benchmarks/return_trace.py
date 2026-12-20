"""R163 审计。仅从库存真实决策前状态查询精确参考，不回写规划器。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from math import fsum
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.diverse import read
from experiments.reliable import evaluate
from experiments.return_trace import (
    ARCHIVE,
    CASES,
    CFG,
    GROUPS,
    PRIOR,
    PROBES,
    TIMES,
    checkpoint,
    target,
)
from namp.training import _digest, _save
from scenarios.shocks import Buffer

from .endurance_inventory import action_index, survival
from .flight_trials import check_state, verify_csv
from .learning import exact
from .reliable_data import verify_main

EPS = 1e-10
STAGES = ("begin", "direct", "local", "backup", "q", "covered", "score")


def nominal():
    """无扰动的一步模型作全时域精确回传，同样不读未来执行冲击。"""
    env = Buffer(0)
    X, Y = env.bounds
    table = {}
    for t in reversed(range(env.limit)):
        for x in range(-X, X + 1):
            for y in range(-Y, Y + 1):
                q = []
                for (u,) in env.actions:
                    s = (*env.advance(x, y, t, u, 0), t + 1)
                    reward = env.event(s) or env.waypoint_reward(s)
                    if not env.event(s) and t + 1 < env.limit:
                        reward += max(table[s])
                    q.append(env.gamma * reward)
                table[x, y, t] = np.array(q)
    return table


def commands(env, actions):
    return [action_index(env, a) for a in actions]


def loss(ref, j):
    return float(max(ref) - ref[j])


def optimal(ref, j):
    return int(loss(ref, j) <= EPS)


def error(ref, ids, values):
    # 同一档多次出现时采用最高分。参考并列时取估计分最高的最优档。
    keep = [v for j, v in zip(ids, values, strict=True) if optimal(ref, j)]
    return float(max(keep) - max(ref)) if keep else None


def changed(a, b):
    return int(np.max(abs(np.subtract(a, b))) > EPS)


def winner(row, stage, ids):
    return ids[int(np.argmax(row[stage]))]


def details(env, row, path, ref):
    assert [s["exp"] for s in row["scales"][-2::-1]] == path
    assert row["scales"][-1]["exp"] == [0, 0, 0]
    assert len(row["depths"]) == len(path) + 1
    assert all(0 <= s["changed"] <= s["writes"] <= s["nodes"] for s in row["scales"])
    ids = commands(env, row["actions"])
    n = len(ids)
    assert all(
        len(row[key]) == n and np.isfinite(row[key]).all()
        for key in (*STAGES, "missing", "std", "cost")
        if key != "covered"
    )
    row["covered"] = np.asarray(row["q"]) - env.gamma * np.array(row["missing"])
    np.testing.assert_allclose(
        row["covered"] - CFG.risk_weight * np.array(row["std"]),
        row["score"],
        atol=1e-12,
        rtol=0,
    )
    winners = {key: winner(row, key, ids) for key in STAGES}
    hits = {key: optimal(ref, j) for key, j in winners.items()}
    f = row["scales"][-1]
    result = dict(
        full=int(set(ids) == set(range(5))),
        present=int(any(optimal(ref, j) for j in ids)),
        root_shift=int(abs(f["inherited"] - f["before"]) > EPS),
        q_direct=changed(row["direct"], row["begin"]),
        q_effect=changed(row["backup"], row["local"]),
        q_commit=changed(row["q"], row["backup"]),
        direct_flip=int(winners["begin"] != winners["direct"]),
        flip=int(winners["local"] != winners["backup"]),
        fixed=int(hits["backup"] > hits["local"]),
        broken=int(hits["backup"] < hits["local"]),
        merit=loss(ref, winners["local"]) - loss(ref, winners["backup"]),
        writes=f["writes"],
        nodes_changed=f["changed"],
        **{k + "_hit": v for k, v in hits.items()},
        **{k + "_loss": loss(ref, j) for k, j in winners.items()},
    )
    return result, ids


def inspect_step(env, step, trace, ref, nom, safe, tag, table):
    records = []
    i = env.steps + 1
    base = dict(**tag, step=i, period="early" if i <= 5 else "prepare" if i <= 10 else "late")
    for k, (row, path) in enumerate(zip(trace, step["paths"], strict=True), 1):
        m, ids = details(env, row, path, ref)
        records.append(m)
        table["iterations"].append(dict(**base, iteration=k, **m))

    def first(key):
        return next((h for h, r in enumerate(records, 1) if r[key]), 0)

    last = trace[-1]
    cmd = action_index(env, step["action"])
    assert step["action"] in last["actions"]
    best = winner(last, "score", ids)
    candidates = np.array(last["q"])
    clean = candidates + np.array(last["cost"])
    raw_err = error(ref, ids, candidates)
    err = error(ref, ids, clean)
    nominal_err = error(nom, ids, clean)
    assert all(m["full"] and m["present"] for m in records), (
        "inventory representative commands missing"
    )
    # 独立于实际执行命令，把同档中分数最高的候选作为该档估值。
    raw_exec = max(v for j, v in zip(ids, clean) if j == cmd)
    optimal_score = max(v for j, v in zip(ids, clean) if optimal(ref, j))
    chosen_loss = loss(ref, cmd)
    corrected = first("fixed")
    result = dict(
        **base,
        x=int(env.s[0]),
        y=int(env.s[1]),
        rounds=len(trace),
        candidates=len(ids),
        optimal_commands=" ".join(
            str(round(2 * env.actions[j][0])) for j in range(5) if optimal(ref, j)
        ),
        actual=round(2 * step["action"][0]),
        hit=optimal(ref, cmd),
        regret=chosen_loss,
        optimal_value=float(max(ref)),
        optimal_estimate=float(optimal_score),
        exec_error=float(raw_exec - ref[cmd]),
        relative_bias=float(optimal_score - raw_exec - chosen_loss),
        error=err,
        raw_error=raw_err,
        nominal_error=nominal_err,
        nominal_hit=optimal(nom, cmd),
        under=int(err < -EPS),
        over=int(err > EPS),
        nominal_under=int(nominal_err < -EPS),
        clean_hit=optimal(ref, ids[int(np.argmax(clean))]),
        score_override=int(cmd != best),
        safety_loss=float((max(safe) - safe[cmd]) / 5 ** (env.limit - env.steps)),
        first_effect=first("q_effect"),
        first_direct=first("q_direct"),
        first_fix=corrected,
        first_correct=first("backup_hit"),
        ever_fixed=int(bool(corrected)),
        kept_fix=int(bool(corrected) and bool(m["q_hit"])),
        executed_fix=int(bool(corrected) and optimal(ref, cmd)),
        any_direct=int(bool(first("q_direct"))),
        any_effect=int(bool(first("q_effect"))),
        any_flip=int(bool(first("flip"))),
        any_root=int(bool(first("root_shift"))),
        first_round_effect=records[0]["q_effect"],
        first_round_correct=records[0]["backup_hit"],
        first_round_fix=records[0]["fixed"],
        any_broken=int(bool(first("broken"))),
        **m,
    )
    for j in range(5):
        bucket = [k for k, a in enumerate(ids) if a == j]
        table["commands"].append(
            dict(
                **tag,
                step=i,
                command=round(2 * env.actions[j][0]),
                exact=float(ref[j]),
                nominal=float(nom[j]),
                optimal=optimal(ref, j),
                executed=int(j == cmd),
                count=len(bucket),
                clean=max(clean[k] for k in bucket),
                **{name: max(last[name][k] for k in bucket) for name in STAGES},
            )
        )
    table["decisions"].append(result)


def branches(row, table):
    r = row["main"]
    g, c = r["stream"], r["case"]
    expected = {(i, k) for i in TIMES for k in (1, 2)} if c in PROBES else set()
    seen = set()
    for b in row["alternatives"]:
        i, k = b["step"], b["iteration"]
        assert i <= len(r["steps"]) and (i, k) not in seen
        seen.add((i, k))
        alt = b["run"]
        if alt is None:
            continue
        env = Buffer(c)
        actual = r["steps"][i - 1 :]
        other = alt["steps"]
        assert alt["chosen"] == actual[0]["paths"][k - 1][0] != alt["other"]
        assert other[0]["paths"][k - 1][0] == alt["other"]
        assert actual[0]["paths"][: k - 1] == other[0]["paths"][: k - 1]
        for s in r["steps"][: i - 1] + other:
            check_state(env, s)
            assert s["reward"] == (env.event(env.s) or env.waypoint_reward(env.s))
        assert env.event(env.s) or env.steps == env.limit
        first = next(
            (
                i + j
                for j, (a, b) in enumerate(zip(actual, other))
                if action_index(env, a["action"]) != action_index(env, b["action"])
            ),
            0,
        )
        if not first:
            assert len(actual) == len(other)

        def total(seq):
            return fsum(env.gamma**j * z["reward"] for j, z in enumerate(seq, 1))

        table["branches"].append(
            dict(
                stream=g,
                case=c,
                step=i,
                iteration=k,
                first=first,
                immediate=int(first == i),
                by_peak=int(0 < first <= 10),
                ever=int(first > 0),
                delta=total(other) - total(actual),
                calls=alt["calls"],
            )
        )
    assert seen == {(i, k) for i, k in expected if i <= len(r["steps"])}


def summarize(table):
    for key in ("decisions", "iterations"):
        for name in ("all", "early", "prepare", "late"):
            batch = [r for r in table[key] if name == "all" or r["period"] == name]
            for g in ("all", "a", "b"):
                group = [r for r in batch if g == "all" or r["stream"] == g]
                table[key + "_summary"].append(
                    dict(
                        period=name,
                        stream=g,
                        n=len(group),
                        **{
                            k: mean(float(r[k]) for r in group)
                            for k, v in group[0].items()
                            if k
                            not in (
                                "stream",
                                "case",
                                "step",
                                "period",
                                "iteration",
                                "optimal_commands",
                                "x",
                                "y",
                                "actual",
                            )
                        },
                    )
                )
    for step in sorted({r["step"] for r in table["decisions"]}):
        subset = [r for r in table["decisions"] if r["step"] == step]
        table["by_step"].append(
            dict(
                step=step,
                n=len(subset),
                hits=sum(r["hit"] for r in subset),
                **{
                    k: mean(r[k] for r in subset)
                    for k in (
                        "regret",
                        "error",
                        "exec_error",
                        "under",
                        "nominal_error",
                        "first_round_effect",
                        "any_effect",
                        "any_flip",
                        "ever_fixed",
                        "executed_fix",
                    )
                },
            )
        )
    prep = [r for r in table["decisions"] if r["period"] == "prepare"]
    for previous, current in [
        ("begin", "direct"),
        ("local", "backup"),
        ("backup", "q"),
        ("q", "covered"),
        ("covered", "score"),
        ("score", "executed"),
    ]:

        def hit(r, k):
            return r[k + "_hit"] if k != "executed" else r["hit"]

        table["stages"].append(
            dict(
                previous=previous,
                current=current,
                n=len(prep),
                before=sum(hit(r, previous) for r in prep),
                after=sum(hit(r, current) for r in prep),
                gained=sum(hit(r, previous) < hit(r, current) for r in prep),
                lost=sum(hit(r, previous) > hit(r, current) for r in prep),
                mean_loss_before=mean(r[previous + "_loss"] for r in prep),
                mean_loss_after=mean(
                    r[current + "_loss"] if current != "executed" else r["regret"] for r in prep
                ),
            )
        )
    draws = np.random.default_rng(163).integers(0, len(CASES), (10000, len(CASES)))
    for period in ("all", "early", "prepare", "late"):
        batch = [r for r in table["decisions"] if period == "all" or r["period"] == period]
        sets = [[r for r in batch if r["case"] == c] for c in CASES]
        sizes = np.array(list(map(len, sets)))[draws].sum(axis=1)
        for key in (
            "hit",
            "regret",
            "error",
            "under",
            "nominal_error",
            "any_effect",
            "any_flip",
            "ever_fixed",
            "executed_fix",
            "safety_loss",
        ):
            tot = np.array([sum(r[key] for r in group) for group in sets])
            lo, hi = np.quantile(tot[draws].sum(axis=1) / sizes, [0.025, 0.975])
            table["intervals"].append(
                dict(period=period, metric=key, estimate=tot.sum() / len(batch), lo=lo, hi=hi)
            )


def audit(folder, pack=None, replan=False):
    if pack:
        folder.mkdir(exist_ok=True, parents=True)
        _save(folder / "config.json.gz", asdict(CFG))
    assert read(folder / "config.json.gz") == read(PRIOR / "config.json.gz") == asdict(CFG)
    table = defaultdict(list)
    truth, nom, survive = exact(), nominal(), survival()
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    assert len(truth) == len(nom) == len(survive) == 5400
    for g, c in GROUPS:
        path = target(folder, g, c)
        if pack:
            _save(path, read(target(pack, g, c)))
        row = read(path)
        r = row["main"]
        assert (r["case"], r["stream"], r["source"]) == (c, g, sources[g])
        if replan and c == CASES.start:
            assert _digest(evaluate(PRIOR, "buffer", g, "r32", c)) == _digest(r)
        env = Buffer(c)
        ret = verify_main(env, r["steps"], r)
        tag = dict(stream=g, case=c)
        table["episodes"].append(
            dict(
                **tag,
                steps=env.steps,
                success=int(not env.event(env.s)),
                discounted=ret,
                calls=r["calls"],
                iterations=r["metrics"]["complete_iterations"],
                prior_calls=r["metrics"]["prior_calls"],
                restored=r["metrics"].get("restored_puct_context_hits", 0),
                source=sources[g],
            )
        )
        env = Buffer(c)
        for step, trace in zip(r["steps"], row["trace"], strict=True):
            state = tuple(env.s)
            inspect_step(env, step, trace, truth[state], nom[state], survive[state], tag, table)
            check_state(env, step)
        branches(row, table)
    summarize(table)
    for key, rows in table.items():
        for r in rows:
            for k, v in r.items():
                if isinstance(v, (float, np.floating)):
                    assert np.isfinite(v)
                    r[k] = round(float(v), 12)
        verify_csv(folder, key, rows, bool(pack))
        print(key, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)

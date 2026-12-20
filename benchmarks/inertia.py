"""重放 R145，核对训练链和精确动作值，按初态汇总精度、控制结果与成本。"""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.inertia_exact import scalar_values, solve, values
from experiments.inertia import (
    ARCHIVE,
    CASES,
    CONFIGS,
    GROUPS,
    SOURCE,
    TRAIN,
    H,
    environment,
    evaluate,
    group,
    read,
)
from namp.training import _digest, _save, _summary

ARMS = (*CONFIGS, "beam", "all", "bound")


def training(folder):
    before = _summary(read(SOURCE))
    logs = []
    for case in TRAIN:
        env = environment(case)
        row = read(folder / str(case) / "episode.json.gz")
        data = read(folder / str(case) / "learner.json.gz")
        end = _summary(data)
        assert row["training"]["loaded"] and row["training"]["before"] == before
        assert row["training"]["after"] == end
        windows = row["windows"]
        assert end["branches"] - before["branches"] == len(windows)
        assert end["c_updates"] - before["c_updates"] == sum(w["c_updates"] for w in windows)
        pairs = [w["pair"] for w in windows if w["pair"]]
        assert end["visits"] - before["visits"] == 2 * len(pairs)
        for w in windows:
            for step in w["steps"]:
                check_state(env, step)
                assert env.event(env.s) == step["event"]
        assert env.steps == row["steps"] and env.event(env.s) == row["event"]
        assert env.event(env.s) or env.steps == H
        logs.append(
            dict(
                case=case,
                steps=env.steps,
                outcome=env.outcome(env.s),
                calls=row["calls"],
                pair_calls=sum(p["calls"] for p in pairs),
                pairs=len(pairs),
                ties=sum(p["advantage"] == 0 for p in pairs),
                **end,
            )
        )
        before = end
    return logs


def check_run(r, source, *, extended=False, cfg=None):
    env = environment(r["case"])
    arm = r["arm"]
    cfg = cfg or CONFIGS[arm]
    assert r["source"] == source
    np.testing.assert_array_equal(env.s, r["initial"])
    for i, s in enumerate(r["steps"]):
        # 首步有预热。后续决策可能完全复用已有格点的动力学样本。
        assert s["calls"] >= 0 if i else s["calls"] > 0
        assert (
            cfg.value_iterations
            <= s["iterations"]
            <= cfg.value_iterations + cfg.root_extra_iterations
        )
        assert 0 <= len(s["path"]) < cfg.max_scales and bool(s["path"]) == (cfg.max_scales > 1)
        a, q = zip(*s["candidates"])
        np.testing.assert_array_equal(a[: len(env.actions)], env.actions)
        assert s["action"] in a and len(a) == len(s["missing"])
        assert np.isfinite(q).all() and np.max(np.abs(a)) <= 1
        check_state(env, s)
    assert r["outcome"] == env.outcome(env.s)
    if arm == "large" and not extended:
        assert env.steps == 1
    else:
        assert env.steps == H or env.event(env.s)
    metrics = r["metrics"]
    assert sum(s["iterations"] for s in r["steps"]) == metrics["complete_iterations"]
    assert sum(s["calls"] for s in r["steps"]) == (
        cfg.warmup
        + len(env.actions)
        + metrics.get("oracle_samples", 0)
        + metrics.get("verification_calls", 0)
    )


def audit_case(case, runs, scalar):
    env = environment(case)
    q, n = values(env, H)
    pruned, m = values(env, H, "bound")
    np.testing.assert_array_equal(q, pruned)
    if scalar:
        original, calls = scalar_values(env, H)
        np.testing.assert_array_equal(q, original)
        assert calls == n
    cap = runs["full"]["steps"][0]["calls"]
    beam, b = values(env, H, "beam", cap)
    # 只有首个动作可取额外拟合值，每个额外首动作的后续仍只用原九个动作。
    ref = {tuple(a): v for a, v in zip(env.actions, q)}
    rows = []
    actions = []
    for arm in ARMS:
        if arm in CONFIGS:
            record = runs[arm]
            step = record["steps"][0]
            a, est = zip(*step["candidates"])
            picked = tuple(step["action"])
            costs = step["calls"]
            raw = np.asarray(est) + env.gamma * np.array(step["missing"])
            verification = step["verify"]["original"] != step["action"]
            closed = arm != "large"
        else:
            a = env.actions
            est, costs = {"beam": (beam, b), "all": (q, n), "bound": (pruned, m)}[arm]
            picked = tuple(a[int(np.argmax(est))])
            raw = est
            verification = False
            closed = False
        for j, (act, v) in enumerate(zip(a, est)):
            key = tuple(act)
            extra = 0
            if key not in ref:
                ref[key], extra = solve(env, key, H)
                assert ref[key] == solve(env, key, H, "bound")[0]
            actions.append(
                dict(
                    case=case,
                    arm=arm,
                    index=j,
                    ax=key[0],
                    ay=key[1],
                    fitted=int(j >= len(q)),
                    chosen=int(key == picked),
                    estimate=v,
                    before_missing_penalty=raw[j],
                    exact=ref[key],
                    extra_audit_calls=extra,
                )
            )
        assert picked in ref
        scores = np.asarray(est)[: len(q)]
        err = scores - q
        best = float(q.max())
        chosen = float(ref[picked])
        row = dict(
            case=case,
            group=group(case),
            arm=arm,
            optimal=best,
            chosen=chosen,
            mae=float(abs(err).mean()),
            mse=float((err**2).mean()),
            bias=float(err.mean()),
            value_error=abs(float(scores.max()) - best),
            raw_mae=float(np.mean(abs(raw[: len(q)] - q))),
            regret=max(0.0, best - chosen),
            hit=int(chosen >= best),
            improved=int(chosen > best),
            retained=int(chosen > 0) if best > 0 else None,
            rep_regret=float(best - q[np.argmax(scores)]),
            fitted=int(picked not in map(tuple, env.actions)),
            verified_change=int(verification),
            calls=costs,
            iterations=step["iterations"] if arm in CONFIGS else None,
            missing=float(sum(step["missing"][: len(q)])) if arm in CONFIGS else None,
            outcome=record["outcome"] if closed else None,
            trajectory_calls=sum(s["calls"] for s in record["steps"]) if closed else None,
            steps=len(record["steps"]) if closed else None,
        )
        rows.append(row)
    for r in rows:
        r["union_regret"] = float(max(ref.values()) - r["chosen"])
    return rows, actions


def summary(rows, arm, label):
    subset = [r for r in rows if r["arm"] == arm and (label == "all" or r["group"] == label)]
    viable = [r for r in subset if r["optimal"] > 0]
    closed = arm in ("full", "single")

    def count(k):
        return sum(r[k] for r in subset)

    def avg(k):
        return mean(r[k] for r in subset)

    return dict(
        arm=arm,
        group=label,
        n=len(subset),
        mae=avg("mae"),
        rmse=float(np.sqrt(avg("mse"))),
        bias=avg("bias"),
        value_error=avg("value_error"),
        raw_mae=avg("raw_mae"),
        regret=avg("regret"),
        union_regret=avg("union_regret"),
        rep_regret=avg("rep_regret"),
        hit=count("hit"),
        improved=count("improved"),
        viable=len(viable),
        retained=sum(r["retained"] for r in viable),
        fitted=count("fitted"),
        verified_change=count("verified_change"),
        calls=count("calls"),
        per_root=avg("calls"),
        goals=sum(r["outcome"] == "goal" for r in subset) if closed else None,
        safe_timeout=sum(r["outcome"] == "running" for r in subset) if closed else None,
        crashed=sum(r["outcome"] in ("boundary", "obstacle") for r in subset)
        if closed
        else None,
        trajectory_calls=count("trajectory_calls") if closed else None,
        steps=count("steps") if closed else None,
    )


def paired(rows):
    by = {(r["case"], r["arm"]): r for r in rows}
    idx = np.array([[i for i in CASES if group(i) == g] for g in GROUPS])
    rng = np.random.default_rng(145)
    samples = (
        np.concatenate([rng.choice(ids, (10000, len(ids))) for ids in idx], axis=1)
        - CASES.start
    )
    output = []
    for arm in ARMS[1:]:
        for metric in ("mae", "regret", "hit", "calls", "union_regret", "value_error"):
            delta = np.array([by[i, "full"][metric] - by[i, arm][metric] for i in CASES])
            lo, hi = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
            output.append(
                dict(
                    other=arm,
                    metric=metric,
                    difference=float(delta.mean()),
                    low=float(lo),
                    high=float(hi),
                    lower=int((delta < 0).sum()),
                    equal=int((delta == 0).sum()),
                    higher=int((delta > 0).sum()),
                )
            )
    return output


def audit(folder, pack=False, scalar=False, replan=False):
    updates = training(folder)
    source = updates[-1]["state_sha256"]
    batches = {}
    for arm in CONFIGS:
        path = folder / f"{arm}.json.gz"
        batch = [read(folder / f"{arm}_{c}.json.gz") for c in CASES] if pack else read(path)
        assert [r["case"] for r in batch] == list(CASES)
        for r in batch:
            assert r["arm"] == arm
            check_run(r, source)
            if replan:
                orig = folder / str(TRAIN[-1]) / "learner.json.gz"
                assert _digest(r) == _digest(evaluate(r["case"], arm, orig))
        batches[arm] = batch
    rows, actions = [], []
    for j, c in enumerate(CASES):
        result, details = audit_case(c, {a: batch[j] for a, batch in batches.items()}, scalar)
        rows.extend(result)
        actions.extend(details)
    stats = [summary(rows, a, g) for a in ARMS for g in ("all", *GROUPS)]
    for key, data in (
        ("training", updates),
        ("cases", rows),
        ("actions", actions),
        ("summary", stats),
        ("paired", paired(rows)),
    ):
        verify_csv(folder, key, data, pack)
    if pack:
        for a, batch in batches.items():
            _save(folder / f"{a}.json.gz", batch)
    for r in stats[::4]:
        print(
            r["arm"], r["mae"], r["regret"], r["hit"], r["retained"], r["per_root"], r["goals"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument(
        "--scalar", action="store_true", help="用原 MuJoCo 递归穷举全部九动作首值"
    )
    parser.add_argument(
        "--replan", action="store_true", help="从固定末态重新规划全部实验并核验摘要"
    )
    args = parser.parse_args()
    audit(args.folder, args.pack, args.scalar, args.replan)

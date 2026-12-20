"""R157。重放原始轨迹与全部反事实扰动，核对输入等价性、最优集合及同输入的价值代价。"""

import argparse
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.input_labels import conflicts, thresholds
from experiments.diverse import _save, read
from experiments.input_grid import CASES, TASK_ORDER, specs
from experiments.input_peak import FRAME, HOLDOUT, LOCKED, REMAINING, TAPES, tape
from experiments.input_repeat import SEEDS, SELECTED
from experiments.input_replay import ARCHIVE, PRIOR
from experiments.ranking import CFG, STREAMS, TASKS
from namp.training import _digest
from namp.trajectory import contrast


def pack_runs(source, folder, mode):
    """发布的压缩包不包含任何重复训练的工作存档。"""
    if mode == "historical":
        rows = [
            r
            for t in TASKS
            for g in STREAMS
            for r in read(source / "replay" / f"{t}_{g}.json.gz")
        ]
    elif mode == "policy":
        rows = read(source / "policy.json.gz")
    elif mode == "exact":
        rows = [read(source / "h2" / f"{t}_{g}_{c}_{s}.json.gz") for c, t, g, s in specs()]
    elif mode == "confirm":
        rows = [
            read(source / "confirm" / f"thermal_{s}_{j}.json.gz")
            for s, j in product((-1, 1), LOCKED)
        ]
    elif mode == "peak":
        rows = [
            read(source / "long" / f"{t}_{s}_{j}.json.gz")
            for t, s, j in product(REMAINING, (-1, 1), range(10))
        ]
    else:
        rows = [
            read(source / f"repeat_{c}_{seed}.json.gz")
            for c in SELECTED
            for seed in (0, *SEEDS)
        ]
    _save(folder / f"{mode}.json.gz", rows)


def check_path(env, path):
    """只读给定冲击序列，核对终止条件和逐步奖励。"""
    for u, r in zip(path["actions"], path["rewards"], strict=True):
        assert not env.event(env.s) and env.steps < env.limit and max(map(abs, u)) <= 1
        s = env.step(u)
        assert r == (env.event(s) or env.waypoint_reward(s))
    assert env.event(env.s) or env.steps == env.limit


def mean_value(r, tree):
    """末两步穷举所有冲击前缀。相同已知历史不能使用不同的下一动作。"""
    env = TASKS[r["task"]][0](r["case"])
    full = set(product(env.shocks, repeat=2))
    decisions = {}
    probability = total = 0.0
    for leaf in tree:
        z = tuple(leaf["noise"])
        assert len(z) == len(leaf["actions"]) and 0 < len(z) <= 2
        expected = np.prod([env.probabilities[env.shocks.index(i)] for i in z])
        assert abs(leaf["prob"] - expected) < 1e-14
        for suffix in product(env.shocks, repeat=2 - len(z)):
            full.remove(z + suffix)
        for i, u in enumerate(leaf["actions"]):
            assert decisions.setdefault(z[:i], u) == u
        env.steps = env.limit - 2
        env.s = np.asarray(r["state"], float)
        env.noise[env.steps : env.steps + len(z)] = z
        check_path(env, leaf)
        probability += expected
        total += expected * sum(env.gamma**i * v for i, v in enumerate(leaf["rewards"], 1))
    assert not full and abs(probability - 1) < 1e-12
    return float(total)


def score_pair(values, indices, eps=CFG.rank_min):
    """同一个可观察输入强制共用一个方向时，计算无法避免的最小平均损失。"""
    scores = np.asarray(values)[:, indices]
    loss = scores.max(axis=1, keepdims=True) - scores
    shared = loss.max(axis=0).min()
    best = [tuple(i for i, v in zip(indices, row, strict=True) if v <= eps) for row in loss]
    return dict(
        left=best[0],
        right=best[1],
        conflict=int(shared > eps),
        conflict_1e4=int(shared > 1e-4),
        conflict_1e3=int(shared > 1e-3),
        min_loss=float(loss.mean(axis=0).min()),
    )


def common(batch, baseline):
    # 同一网格内的两个物理状态必须不同，但观测、尺度、候选表与原策略不能改变。
    first = batch[0]
    for r in batch:
        for k in ("task", "source", "matrix", "heads", "policy"):
            assert r[k] == baseline[k]
        for k in ("choices", "point", "width"):
            assert r[k] == first[k]
    assert len({tuple(r["state"]) for r in batch}) == 2
    assert len(first["choices"]) == 10 and len(baseline["shortlist"]) == CFG.search_budget
    return first["choices"].index(first["policy"])


def compare(baseline, values):
    for scope, indices in (("all", list(range(10))), ("puct", baseline["shortlist"])):
        yield dict(
            task=baseline["task"],
            stream=baseline["stream"],
            case=baseline["case"],
            scope=scope,
            indices=tuple(indices),
            **score_pair(values, indices),
        )


def exact(rows, policies):
    summaries, values = [], []
    assert len(rows) == len(CASES) * len(TASK_ORDER) * len(STREAMS) * 2
    for c, t, g in product(CASES, TASK_ORDER, STREAMS):
        a, b = [r for r in rows if (r["case"], r["task"], r["stream"]) == (c, t, g)]
        baseline = policies[t, g, c]
        assert a["side"] == -1 and b["side"] == 1
        policy = common([a, b], baseline)
        q = []
        for r in (a, b):
            assert r["remaining"] == 2 and len(r["branches"]) == 10
            assert r["branches"][policy][0]["actions"][0] == baseline["action"]
            if t == "buffer":
                assert all(x == round(x) for x in r["state"])
            v = [mean_value(r, tree) for tree in r["branches"]]
            q.append(v)
            for i, score in enumerate(v):
                values.append(
                    dict(
                        task=t,
                        stream=g,
                        case=c,
                        side=r["side"],
                        x=r["state"][0],
                        y=r["state"][1],
                        index=i,
                        direction=tuple(r["choices"][i]),
                        policy=int(policy == i),
                        action=r["branches"][i][0]["actions"][0][0],
                        value=score,
                        loss=max(v) - score,
                    )
                )
        summaries.extend(compare(baseline, q))
    return summaries, values


def peak(rows, policies, confirm=False):
    seeds, indices = (HOLDOUT, LOCKED) if confirm else (TAPES, range(10))
    summaries, values = [], []
    for t in ("thermal",) if confirm else REMAINING:
        h = REMAINING[t]
        batch = [r for r in rows if r["task"] == t]
        base = policies[t, "a", FRAME]
        policy = common(batch, base)
        scores = np.zeros((2, 10, len(seeds)))
        outcomes = np.zeros_like(scores)
        for (s, j), r in zip(product((-1, 1), indices), batch, strict=True):
            assert (r["side"], r["index"]) == (s, j)
            for i, (seed, trial) in enumerate(zip(seeds, r["trials"], strict=True)):
                assert seed == trial["seed"]
                env = TASKS[t][0](FRAME)
                env.steps = env.limit - h
                env.s = np.array(r["state"])
                env.noise = tape(env, seed)
                check_path(env, trial)
                assert trial["actions"][0] == r["trials"][0]["actions"][0]
                if j == policy:
                    assert trial["actions"][0] == base["action"]
                rewards = trial["rewards"]
                _, _, gap = contrast(rewards, [0.0], h, env.gamma, CFG.window)
                scores[int(s > 0), j, i] = gap
                outcomes[int(s > 0), j, i] = int(not env.event(env.s))
            vals = scores[int(s > 0), j]
            values.append(
                dict(
                    task=t,
                    side=s,
                    x=r["state"][0],
                    y=r["state"][1],
                    index=j,
                    direction=tuple(r["choices"][j]),
                    policy=int(j == policy),
                    action=r["trials"][0]["actions"][0][0],
                    mean=vals.mean(),
                    success=int(outcomes[int(s > 0), j].sum()),
                    **{str(seed): v for seed, v in zip(seeds, vals, strict=True)},
                )
            )
        if confirm:
            # 只比较在发现阶段固定的方向，不重新从十个方向里挑选。
            for side, v in zip((-1, 1), scores, strict=True):
                for left, right in ((7, 4), (5, 4), (7, 2), (4, 2)):
                    summaries.append(
                        paired_stats(v[left] - v[right], side=side, left=left, right=right)
                    )
            continue
        for name, subset in (
            ("all", slice(None)),
            ("first3", slice(3)),
            ("last3", slice(3, None)),
        ):
            for row in compare(base, scores[:, :, subset].mean(axis=-1)):
                summaries.append(dict(tapes=name, **row))
    return summaries, values


def paired_stats(d, **keys):
    """以单条未来扰动序列为重采样单位。固定状态上的探索性区间。"""
    draws = np.random.default_rng(157).choice(d, (10000, len(d)), replace=True)
    lo, hi = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return dict(
        **keys,
        n=len(d),
        left_wins=int((d > CFG.rank_min).sum()),
        right_wins=int((d < -CFG.rank_min).sum()),
        mean=float(d.mean()),
        lo=lo,
        hi=hi,
    )


def repeat(rows, labels):
    source = read(PRIOR / "b/servo/train.json.gz")
    for (c, seed), r in zip(product(SELECTED, (0, *SEEDS)), rows, strict=True):
        start = SELECTED[c]
        assert (r["case"], r["seed"], r["step"]) == (c, seed, start)
        log = source[STREAMS["b"].index(c)]["windows"][0]
        ref = next(
            x
            for x in labels
            if (x["task"], x["stream"], x["case"], x["step"]) == ("servo", "b", c, start)
        )
        for branch in ("main", "alt"):
            env = TASKS["servo"][0](c)
            for step in log["steps"][:start]:
                env.step(step["action"])
            assert env.s.tolist() == ref["state"]
            if seed:
                env.noise[start:] = tape(env, seed)[: env.limit - start]
            check_path(env, r[branch])
        _, gaps, gap = contrast(
            r["main"]["rewards"], r["alt"]["rewards"], env.limit - start, env.gamma, CFG.window
        )
        assert r["gaps"] == gaps and r["gap"] == gap
        if not seed:
            assert ref["gap"] == gap
        yield dict(
            case=c,
            step=start,
            seed=seed,
            gap=gap,
            terminal_gap=gaps[-1],
            sign=int(np.sign(gap)) if abs(gap) > CFG.rank_min else 0,
        )


def audit(folder, source=None):
    assert asdict(CFG) == read(PRIOR / "config.json.gz")
    if source:
        folder.mkdir(parents=True, exist_ok=True)
        for mode in ("historical", "policy", "exact", "peak", "confirm", "repeat"):
            pack_runs(source, folder, mode)
    labels = read(folder / "historical.json.gz")
    records, pairs = conflicts(labels)
    policies = {(r["task"], r["stream"], r["case"]): r for r in read(folder / "policy.json.gz")}
    for (t, g, c), r in policies.items():
        assert r["source"] == _digest(read(PRIOR / g / t / "learner.json.gz"))
    matches, values = exact(read(folder / "exact.json.gz"), policies)
    long, returns = peak(read(folder / "peak.json.gz"), policies)
    paired, locked = peak(read(folder / "confirm.json.gz"), policies, True)
    new = list(repeat(read(folder / "repeat.json.gz"), labels))
    robustness = [
        paired_stats(np.array([r["gap"] for r in new if r["case"] == c and r["seed"]]), case=c)
        for c in SELECTED
    ]
    for name, data in [
        ("confirmation", paired),
        ("locked", locked),
        ("robustness", robustness),
        ("labels", records),
        ("neighbors", pairs),
        ("thresholds", list(thresholds(records, pairs))),
        ("matches", matches),
        ("values", values),
        ("peak_matches", long),
        ("peak_values", returns),
        ("repeated", new),
    ]:
        verify_csv(folder, name, data, bool(source))
        print(name, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

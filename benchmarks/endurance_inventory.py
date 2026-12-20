"""R162 事后库存诊断。通过精确动态规划检查高峰前的调档机会，不参与规划。"""

import argparse
from pathlib import Path

from experiments.diverse import read
from experiments.endurance import ARCHIVE, CFG, START, TEST
from scenarios.shocks import Buffer

from .flight_trials import verify_csv
from .learning import exact


def survival():
    """用 5 的整数幂作分母，精确求出每个状态、每个调档动作的后续最优安全概率。"""
    e = Buffer(0)
    assert tuple(e.probabilities) == (0.2, 0.6, 0.2) and tuple(e.shocks) == (-1, 0, 1)
    X, Y = e.bounds
    q = {}
    for t in reversed(range(e.limit)):
        for x in range(-X, X + 1):
            for y in range(-Y, Y + 1):
                row = []
                for (u,) in e.actions:
                    n = 0
                    for z, w in zip(e.shocks, (1, 3, 1), strict=True):
                        s = (*e.advance(x, y, t, u, z), t + 1)
                        if not e.event(s):
                            n += w * (1 if t + 1 == e.limit else max(q[s]))
                    row.append(n)
                assert 0 <= min(row) <= max(row) <= 5 ** (e.limit - t)
                q[x, y, t] = row
    assert len(q) == 5400
    return q


def action_index(env, a):
    return next(i for i, (u,) in enumerate(env.actions) if round(2 * u) == round(2 * a[0]))


def trajectories(test, q, val):
    assert set(q) == set(val)
    rows = []
    reference = []
    for c in TEST:
        for mode in ("safety", "reward"):
            env = Buffer(c)
            while env.steps < env.limit and not env.event(env.s):
                state = tuple(env.s)
                if mode == "safety":
                    # 先最大化安全概率，平局按期望回报打破。
                    j = max(range(5), key=lambda j: (q[state][j], val[state][j]))
                else:
                    j = int(val[state].argmax())
                env.step(env.actions[j])
            reference.append(
                dict(case=c, mode=mode, safe=int(not env.event(env.s)), steps=env.steps)
            )
        for g in "ab":
            for k in ("initial", "r32"):
                r = test[c, g, k]
                env = Buffer(c)
                base = dict(case=c, stream=g, phase=k)
                for i, step in enumerate(r["steps"]):
                    s = tuple(env.s)
                    assert i == s[2] and not env.event(s)
                    u = step["action"][0]
                    j = action_index(env, step["action"])
                    for z in env.shocks:
                        assert env.advance(*s, u, z) == env.advance(*s, env.actions[j][0], z)
                    denom = 5 ** (env.limit - i)
                    p = max(q[s]) / denom
                    rows.append(
                        dict(
                            **base,
                            step=i + 1,
                            x=s[0],
                            y=s[1],
                            command=round(2 * u),
                            survival=p,
                            conditional=q[s][j] / denom,
                            loss=(max(q[s]) - q[s][j]) / denom,
                            regret=float(max(val[s]) - val[s][j]),
                            impossible=int(max(q[s]) == 0),
                        )
                    )
                    env.step(step["action"])
                    assert env.s.tolist() == step["state"]
                assert env.steps == env.limit or env.event(env.s)

    return rows, reference


def summarize(rows):
    """保留全部配对记录作为分母，已越界的前缀贡献零。"""
    takeover = []
    n = len(TEST) * 2
    for k in ("initial", "r32"):
        group = [r for r in rows if r["phase"] == k]
        for i in range(1, Buffer.limit + 1):
            batch = [r for r in group if r["step"] == i]
            takeover.append(
                dict(
                    phase=k,
                    executed=i - 1,
                    alive=len(batch),
                    best_safety=sum(r["survival"] for r in batch) / n,
                    below_5pct=n - sum(r["survival"] >= 0.05 for r in batch),
                    zero=n - sum(not r["impossible"] for r in batch),
                    action_loss=sum(r["loss"] for r in batch) / n,
                    reward_regret=sum(r["regret"] for r in batch) / n,
                )
            )
    return takeover


def feedback(folder, probs, values):
    """区分当步调档指令变化和三个后缀中任意时刻的指令变化。"""
    samples = []
    for g in "ab":
        logs = read(folder / "r32" / g / "buffer/train.json.gz")
        for idx, r in enumerate(logs):
            w = r["windows"][0]
            updates = iter(w["updates"])
            seed = START[g] + idx
            env = Buffer(seed)
            locations = {p["step"]: p for p in w["pairs"]}
            for i, s in enumerate(w["steps"]):
                a = s["action"]
                st = tuple(env.s)
                j = action_index(env, a)
                row = dict(
                    case=seed,
                    stream=g,
                    step=i + 1,
                    part="early" if i < 5 else "prepare" if i < 10 else "peak_and_later",
                    regret=float(max(values[st]) - values[st][j]),
                    sampled=int(i in locations),
                    immediate=0,
                    any_changed=0,
                    active=0,
                    weight=0.0,
                    alternative_survival_gain=None,
                    alternative_reward_gain=None,
                )
                if i in locations:
                    p = locations[i]
                    b = p["alt"]["actions"][0]
                    alt_index = action_index(env, b)
                    row["immediate"] = int(alt_index != j)
                    row["alternative_survival_gain"] = (
                        probs[st][alt_index] - probs[st][j]
                    ) / 5 ** (env.limit - i)
                    row["alternative_reward_gain"] = float(
                        values[st][alt_index] - values[st][j]
                    )
                    paths = [([z["action"] for z in w["steps"][i:]], p["alt"]["actions"])]
                    paths.extend(
                        (z["main"]["actions"], z["alt"]["actions"]) for z in p["repeats"]
                    )
                    row["any_changed"] = int(
                        any(
                            any(
                                action_index(env, m) != action_index(env, n)
                                for m, n in zip(x, y)
                            )
                            for x, y in paths
                        )
                    )
                    if abs(p["gap"]) > CFG.rank_min:
                        row["active"] = 1
                        row["weight"] = next(updates)["weight"]
                        assert row["any_changed"]
                samples.append(row)
                env.step(a)
                assert env.s.tolist() == s["state"]
            assert next(updates, None) is None

    return samples


def audit(folder, write=False):
    q, values = survival(), exact()
    test = {
        (r["case"], r["stream"], r["phase"]): r
        for r in read(folder / "test.json.gz")
        if r["task"] == "buffer" and r["phase"] in ("initial", "r32")
    }
    assert len(test) == len(TEST) * 4
    rows, reference = trajectories(test, q, values)
    for name, batch in [
        ("inventory_states", rows),
        ("inventory_reference", reference),
        ("takeover", summarize(rows)),
        ("inventory_training", feedback(folder, q, values)),
    ]:
        verify_csv(folder, name, batch, write)
        print(name, len(batch))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.write)

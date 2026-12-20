"""只读 R156 的真实训练记录。重放 R160 前缀、两条扰动序列及全部分支。"""

from dataclasses import asdict
from functools import lru_cache

import numpy as np

from benchmarks.input_audit import check_path
from experiments.diverse import _save, read
from experiments.input_peak import tape
from experiments.ranking import CFG, STREAMS, TASKS
from experiments.timing_trials import PHASES, PRIOR, seeds, slots, specs, times
from namp.training import _digest
from namp.trajectory import contrast


def compare_paths(base, alt, left, gamma):
    """首个动作分歧从 1 计数。0 表示整个后缀都相同。正差支持原选择。"""
    h, delta, gap = contrast(base["rewards"], alt["rewards"], left, gamma, CFG.window)
    first = next(
        (
            i
            for i, (a, b) in enumerate(zip(base["actions"], alt["actions"]), 1)
            if not np.allclose(a, b, rtol=0, atol=1e-12)
        ),
        0,
    )
    return dict(
        gap=gap,
        full=delta[-1],
        d4=dict(zip(h, delta)).get(4),
        d8=dict(zip(h, delta)).get(8),
        first=first,
        safe=int(base["rewards"][-1] != -1),
        other_safe=int(alt["rewards"][-1] != -1),
    )


def weight(gap, entries):
    if abs(gap) <= CFG.rank_min:
        return 0.0
    return abs(gap) / (abs(gap) + CFG.rank_scale) * (0.25 if entries == 1 else 1.0)


def historical():
    """核对真实探索期间每条比较的坐标、回报标签及 C 更新权重。"""
    saved = read(PRIOR.parent / "portability157" / "historical.json.gz")
    index = {(r["task"], r["case"], r["step"]): r for r in saved}
    assert len(index) == len(saved)
    for t, (make, _) in TASKS.items():
        for g, cases in STREAMS.items():
            runs = read(PRIOR / g / t / "train.json.gz")
            for c, log in zip(cases, runs, strict=True):
                (w,) = log["windows"]
                updates = iter(w["updates"])
                steps = w["steps"]
                for pair in w["pairs"]:
                    step = pair["step"]
                    r = index.pop((t, c, step))
                    i, j = r["iteration"], r["depth"]
                    counts = [len(p) for p in steps[step]["paths"]]
                    assert j < counts[i] and sum(counts[:i]) + j == pair["level"] == r["level"]
                    assert all(
                        pair[k] == r[k] for k in ("direction", "alternative", "gaps", "gap")
                    )
                    env = make(c)
                    for s in steps[:step]:
                        env.step(s["action"])
                    assert env.s.tolist() == r["state"]
                    base = dict(
                        actions=[s["action"] for s in steps[step:]],
                        rewards=[s["reward"] for s in steps[step:]],
                    )
                    for branch in (base, pair["alt"]):
                        env.steps = step
                        env.s = np.array(r["state"])
                        check_path(env, branch)
                    both = compare_paths(base, pair["alt"], env.limit - step, env.gamma)
                    assert both["gap"] == pair["gap"]
                    entries = sum(x[-1] > 0 for x in r["matrix"])
                    mass = weight(both["gap"], entries)
                    if mass:
                        assert mass == next(updates)["weight"]
                    yield dict(
                        task=t,
                        case=c,
                        stream=g,
                        step=step,
                        iteration=i + 1,
                        level=j + 1,
                        third=1 + 3 * step // env.limit,
                        entries=entries,
                        weight=mass,
                        **both,
                    )
                assert next(updates, None) is None
    assert not index


@lru_cache(maxsize=12)
def source_hash(task, stream):
    return _digest(read(PRIOR / stream / task / "learner.json.gz"))


def replay(row):
    t, c, p = row["task"], row["case"], row["phase"]
    g = "a" if c % 2 else "b"
    assert row["stream"] == g and row["source"] == source_hash(t, g)
    env = TASKS[t][0](c)
    step = times(t)[PHASES.index(p)]
    for action in row["prefix"]:
        assert not env.event(env.s) and env.steps < step
        env.step(action)
    assert row["step"] == step and env.s.tolist() == row["state"]
    if env.event(env.s):
        assert "base" not in row and "pairs" not in row
        return []
    assert env.steps == step and len(row["counts"]) in range(
        CFG.value_iterations, CFG.value_iterations + CFG.root_extra_iterations + 1
    )
    left = env.limit - step

    def verify(paths):
        assert [x["seed"] for x in paths] == seeds(t, c, p)
        assert paths[0]["actions"][0] == paths[1]["actions"][0]
        for x in paths:
            env.s = np.array(row["state"])
            env.steps = step
            env.noise = tape(env, x["seed"])
            check_path(env, x)

    verify(row["base"])
    available = set(slots(row["counts"]))
    output = []
    for pair in row["pairs"]:
        i, j, k = pair["iteration"], pair["level"], pair["index"]
        available.remove((i, j, k))
        assert pair["picked"] != pair["alternate"] and pair["entries"] >= 1
        assert pair["counts"][: i - 1] == row["counts"][: i - 1] and pair["counts"][i - 1] >= j
        verify(pair["paths"])
        measures = [
            compare_paths(x, y, left, env.gamma)
            for x, y in zip(row["base"], pair["paths"], strict=True)
        ]
        output.append((pair, measures))
    return output


def load(folder, source):
    assert asdict(CFG) == read(PRIOR / "config.json.gz")
    keys = specs()
    assert len(set(z for k in keys for z in seeds(*k))) == 2 * len(keys)
    target = folder / "trials.json.gz"
    if source:
        folder.mkdir(parents=True, exist_ok=True)
        _save(target, [read(source / f"{t}_{c}_{p}.json.gz") for t, c, p in keys])
    previous = {}
    for r, key in zip(read(target), keys, strict=True):
        assert (r["task"], r["case"], r["phase"]) == key
        prefix = previous.get(key[:2], [])
        assert prefix == r["prefix"][: len(prefix)]
        previous[key[:2]] = r["prefix"]
        yield r, replay(r)

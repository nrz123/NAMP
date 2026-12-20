"""复核扰动、决策时间与存档，并将同一状态的各次选向回报拼为一张表。"""

from dataclasses import asdict

import numpy as np

from benchmarks.input_audit import check_path
from benchmarks.input_dataset import observation
from benchmarks.input_probe import order
from experiments.direction_trials import PRIOR, TEST, seeds
from experiments.diverse import _save, read
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import tape
from experiments.input_replay import PRIOR as CHECKPOINT
from experiments.input_trials import CASES, START
from experiments.ranking import CFG, TASKS
from namp.training import _digest
from namp.trajectory import contrast


def initial(row):
    t, c = row["task"], row["case"]
    env = TASKS[t][0](c)
    assert row["stream"] == ("a" if c % 2 else "b")
    if c in CASES:
        assert not row["prefix"]
        env.steps = START[t] if c < 158105 else env.limit - 8
        env.s[2] = env.steps
    else:
        for action in row["prefix"]:
            assert not env.event(env.s) and env.steps < START[t]
            env.step(action)
        assert env.steps == START[t] or env.event(env.s)
    assert env.s.tolist() == row["state"] and env.steps == row["step"]
    return env


def returns(row, paths, noise):
    env = initial(row)
    if noise is not None:
        env.noise = tape(env, noise)
    left = env.limit - env.steps
    q, ok = [], []
    for path in paths:
        env.s = np.array(row["state"])
        env.steps = row["step"]
        assert path.get("seed") == noise
        check_path(env, path)
        q.append(contrast(path["rewards"], [0], left, env.gamma, CFG.window)[2])
        ok.append(int(not env.event(env.s)))
    return q, ok


def verify(row, base):
    t, c = row["task"], row["case"]
    env = initial(row)
    if env.event(env.s):
        assert c in TEST and not row["trials"]
        assert row["source"] == _digest(
            read(CHECKPOINT / row["stream"] / t / "learner.json.gz")
        )
        return None
    trials = row["trials"]
    assert len(trials) == len(row["choices"]) == len(set(row["heads"])) == 10
    assert len(set(map(tuple, row["choices"]))) == 10
    assert len(row["visits"]) == len(row["scores"]) == 10
    assert max(row["scores"]) < CFG.fuse_score
    ranking = order(row["prior"], row["scores"])
    assert ranking[: CFG.search_budget].tolist() == row["shortlist"]
    assert row["choices"][ranking[0]] == row["policy"]
    paths = list(zip(*trials, strict=True))
    ids = seeds(t, c)
    if c in CASES:
        assert all(row[k] == v for k, v in base.items() if k != "paths")
        paths.insert(0, base["paths"])
        ids.insert(0, None)
    assert all(
        len({tuple(z["actions"][0]) for z in col}) == 1 for col in zip(*paths, strict=True)
    )
    values, success = zip(
        *(returns(row, batch, s) for batch, s in zip(paths, ids, strict=True))
    )
    return observation(
        "new",
        row,
        row["features"],
        q=np.array(values),
        success=np.array(success),
        scores=row["scores"],
        prior=row["prior"],
        visits=row["visits"],
        shortlist=row["shortlist"],
    )


def load(folder, source=None):
    assert asdict(CFG) == read(CHECKPOINT / "config.json.gz")
    previous = {(r["task"], r["case"]): r for r in read(PRIOR / "trials.json.gz")}
    cases = [(t, c) for c in (*CASES, *TEST) for t in TASK_ORDER]
    if source:
        folder.mkdir(parents=True, exist_ok=True)
        for key, subset in [("repeat", CASES), ("natural", TEST)]:
            data = [read(source / f"{t}_{c}.json.gz") for t, c in cases if c in subset]
            _save(folder / f"{key}.json.gz", data)
    records = read(folder / "repeat.json.gz") + read(folder / "natural.json.gz")
    assert [(r["task"], r["case"]) for r in records] == cases
    assert len({s for t, c in cases for s in seeds(t, c)}) == 2 * len(cases)
    summaries, rows = [], []
    for r in records:
        t, c = r["task"], r["case"]
        current = verify(r, previous.get((t, c)))
        if current:
            rows.append(current)
        summaries.append(
            dict(
                task=t,
                case=c,
                stream=r["stream"],
                step=r["step"],
                prefix=len(r["prefix"]),
                reached=int(current is not None),
                trials=sum(map(len, r["trials"])),
                steps=sum(len(p["actions"]) for col in r["trials"] for p in col),
            )
        )
    assert all(r["case"] in CASES for r in rows[:48])
    return rows, summaries

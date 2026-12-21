"""Re-integrate physical steps; verify paired training, cases, shadows and budgets."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from experiments.flight197 import CAP, CONFIG, DISTANCES, LIMIT, TEST, TRAIN, Flight
from experiments.flight197_run import ANGULAR, ARMS, coast, flags
from experiments.hover180 import read, snapshot
from experiments.hover181 import stream
from namp.reliability import combine
from namp.training import _save, _summary
from namp.trajectory import contrast


def costs(n, t):
    # Short terminal steps can fall within one process CPU clock tick.
    assert 0 < n <= CAP and 0 <= t <= LIMIT


def replay(e, items):
    for action, n, t in items:
        costs(n, t)
        assert not e.event(e.s) and e.steps < e.limit and np.max(np.abs(action)) <= 1
        e.step(action)
    assert e.event(e.s) or e.steps == e.limit
    return e.event(e.s)


def branch(e, record):
    sim = deepcopy(e)
    rewards = []
    for action in record["actions"]:
        assert not sim.event(sim.s) and sim.steps < sim.limit
        sim.step(action)
        rewards.append(sim.event(sim.s))
    assert rewards == record["rewards"] and (rewards[-1] or sim.steps == sim.limit)
    return rewards


def training(root, g):
    folder = root / g
    s = read(folder / "training.json.gz")
    old = read(snapshot(g))
    first = read(folder / "imported.json.gz")
    last = read(folder / "learned.json.gz")
    assert s["config"] == asdict(CONFIG) and s["original"] == _summary(old)
    assert (
        first == dict(old, identity=first["identity"]) and first["identity"] == last["identity"]
    )
    prev = _summary(first)
    assert [z["seed"] for z in s["episodes"]] == list(TRAIN[g])
    assert not set(TEST).intersection(TRAIN[g])
    for i, z in enumerate(s["episodes"]):
        assert z["distance"] == DISTANCES[(i + (g == "b")) % 3]
        e = Flight(z["seed"], z["distance"])
        w = z["window"]
        before = z["info"]["before"]
        prev_after = z["info"]["after"]
        assert (
            prev == before and before["branches"] + 1 == prev_after["branches"] == w["branch"]
        )
        assert prev_after["visits"] == before["visits"] + 2 * len(w["pairs"])
        assert prev_after["c_updates"] == before["c_updates"] + len(w["updates"])
        prev = prev_after
        rewards = [row["reward"] for row in w["steps"]]
        count = len(rewards)
        for t, step in enumerate(w["steps"]):
            assert not e.event(e.s)
            for pair in w["pairs"]:
                if t != pair["step"]:
                    continue
                left = e.limit - t

                def gap(a, b):
                    return contrast(a, b, left, e.gamma, CONFIG.window)[-1]

                obs = gap(rewards[t:], branch(e, pair["alt"]))
                assert obs == pair["observed"]
                count += len(pair["alt"]["actions"])
                values = [obs]
                for rep in pair["repeats"]:
                    other = deepcopy(e)
                    other.resample_future(rep["seed"])
                    x, y = branch(other, rep["main"]), branch(other, rep["alt"])
                    count += len(x) + len(y)
                    assert gap(x, y) == rep["gap"]
                    values.append(rep["gap"])
                assert combine(values) == (pair["gap"], pair["reliability"])
            e.step(step["action"])
            assert np.array_equal(e.s, step["state"]) and step["reward"] == e.event(e.s)
        assert e.event(e.s) or e.steps == e.limit
        assert count == len(z["costs"])
        for n, t in z["costs"]:
            costs(n, t)
    assert _summary(last) == prev
    return s


def stage(folder, axes, c):
    data = []
    for k in range(3):
        prefix = folder / f"{c}_{k}"
        rows = {a: read(folder / f"{prefix.name}_{a}.json.gz") for a in ARMS}
        probes = []
        if any(s["strict"] for s in rows["post"]["records"]):
            probes = read(folder / f"{prefix.name}_probe.json.gz")
        data.append(dict(flights=rows, probes=probes))
    return dict(data=data, axes=[read(axes / f"{c}_{j}.json.gz") for j in range(12)])


def check_one(c, k, group):
    distance = DISTANCES[k]
    coast_ref = coast(c, distance)
    base = group["flights"]["post"]
    assert set(group["flights"]) == set(ARMS)
    for arm, z in group["flights"].items():
        e = Flight(c, distance)
        assert (z["seed"], z["group"], z["distance"], z["arm"]) == (c, stream(c), distance, arm)
        assert np.array_equal(e.goal, z["goal"]) and np.array_equal(e.s, z["start"])
        assert z["h"] == base["h"] and z["origin"] == base["origin"]
        assert np.array_equal(coast_ref["end"], z["coast"]["end"])
        assert coast_ref["event"] == z["coast"]["event"]
        records = z["records"]
        total = 0
        for r in records:
            assert not e.event(e.s) and e.steps < e.limit
            costs(r["calls"], r["cpu"])
            assert len(r["q"]) == 17 and np.all(np.isfinite(r["q"]))
            assert len(r["paths"]) == len(r["contacts"]) == len(r["v"]) in (3, 4)
            assert all(r[key] == v for key, v in flags(r).items())
            for path, part in zip(r["paths"], r["contacts"], strict=True):
                assert len(path) + 1 == len(part) and len(path) <= 3
                if arm == "fine":
                    assert not path
                else:
                    assert path
                    increments = np.diff([[0] * 12] + path, axis=0)
                    assert np.min(increments) >= 0 and max(path[-1]) <= CONFIG.max_exp
                    if arm == "angular":
                        assert (increments == ANGULAR).all()
                    if arm == "uniform":
                        assert (increments == 1).all()
                    if arm == "random":
                        assert (increments.sum(axis=1) == 6).all() and increments.max() == 1
                assert all(
                    0 <= m <= 1 + 1e-10 and 1 <= d <= CONFIG.depth for m, _, d, _ in part
                )
                total += 1
            if r["coarse"] and arm not in ("neutral", "net"):
                cf = r["counter"]
                costs(cf["calls"], cf["cpu"])
                assert cf["dq"] == max(abs(np.subtract(r["q"], cf["null_q"])))
                assert cf["dv"] == cf["null_v"][-1] - r["v"][-1]
                assert cf["changed"] == (
                    max(abs(np.subtract(r["action"], cf["null_action"]))) > 1e-6
                )
            e.step(r["action"])
            assert np.array_equal(e.s, r["state"]) and e.event(e.s) == r["event"]
        m = z["metrics"]
        assert (
            (e.steps == e.limit or e.event(e.s))
            and e.steps == z["steps"]
            and z["event"] == e.event(e.s)
        )
        assert m["complete_iterations"] == total == m["direction_searches"]
        assert m["oracle_samples"] + CONFIG.warmup + 17 == sum(r["calls"] for r in records)
        assert m.get("coarse_frontier_added", 0) == 0

    expected = [i for i, r in enumerate(base["records"]) if r["strict"]]
    assert [z["step"] for z in group["probes"]] == expected
    for z in group["probes"]:
        t = z["step"]
        e = Flight(c, distance)
        for r in base["records"][:t]:
            e.step(r["action"])
        costs(*z["repeat"])
        local = z["local_fine"]
        costs(local["calls"], local["cpu"])
        assert not any(local["paths"])
        assert np.array_equal(
            z["continuation"][0][0], base["records"][t]["counter"]["null_action"]
        )
        assert replay(e, z["continuation"]) == z["event"] and np.array_equal(e.s, z["end"])
        for part, edges in zip(base["records"][t]["contacts"], z["edges"], strict=True):
            for level, row in enumerate(part[1:], 1):
                hit = edges.get(str(level), [])
                assert abs(row[0] - sum(x[1] for x in hit)) < 1e-10
                for d, m, _, center in hit:
                    assert 0 < d <= CONFIG.depth and m > 0
                    assert e.event(np.array(base["origin"]) + np.array(base["h"]) * center) == 1


def check(c, data):
    assert len(data["data"]) == 3 and len(data["axes"]) == 12
    for k, group in enumerate(data["data"]):
        check_one(c, k, group)
    for j, z in enumerate(data["axes"]):
        assert c == z["seed"] and j == z["axis"]
        e = Flight(c, DISTANCES[-1])
        assert replay(e, z["log"]) == z["event"] and np.array_equal(e.s, z["end"])


def load(root, folder=None, axes=None):
    tr = [training(root, g) for g in TRAIN]
    cases = {}
    for c in TEST:
        path = root / f"{c}.json.gz"
        data = stage(folder, axes, c) if folder else read(path)
        check(c, data)
        if folder:
            _save(path, data)
        cases[c] = data
    return tr, cases


def action_results(root, cases):
    data = read(root / "actions.json.gz")
    outcomes = {}
    expected = {
        (c, k, x["step"])
        for c, doc in cases.items()
        for k, g in enumerate(doc["data"])
        for x in g["probes"]
    }
    for row in data:
        c, k, t = row["seed"], row["k"], row["step"]
        e = Flight(c, DISTANCES[k])
        a = cases[c]["data"][k]["flights"]["post"]["records"]
        assert replay(e, row["log"]) == row["event"] and np.array_equal(e.s, row["end"])
        assert [x[0] for x in row["log"][:t]] == [s["action"] for s in a[:t]]
        assert a[t]["counter"]["null_action"] == row["log"][t][0]
        outcomes[c, k, t] = row["event"]
    assert set(outcomes) == expected and len(outcomes) == len(data)
    return outcomes

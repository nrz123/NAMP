"""Reconstruct scores of primitive actions and continuous commands on the same state."""

import numpy as np

from benchmarks.flight207_cases import TOL, bill, replay
from experiments.flight207_menu import winds
from scenarios.flight203 import Flight


def score(e, s, i, actions, log, bills):
    ids = log["indices"]
    assert len(ids) == len(actions)
    cache = {}
    scores = []
    for j, a in zip(ids, actions, strict=True):
        k = tuple(a)
        if k not in cache:
            assert j == len(cache)
            scores.append(replay(e, s, i, a, log["values"][j], bills))
            cache[k] = j
        assert cache[k] == j
    assert len(scores) == len(log["values"])
    return [scores[j] for j in ids]


def verify(bank, entry):
    c, t, i, group = (entry[k] for k in ("seed", "task", "step", "group"))
    e = Flight(c, t)
    f = bank["full"]
    assert f["checkpoint"] == entry["checkpoint"] and (c, t) == (f["seed"], f["task"])
    log = f["log"]
    pair = bank["pairs"][i]
    assert pair["group"] == group
    probes = pair["probes"]
    names = entry["names"]
    assert names == ["full", *probes]
    ref = {"full": log[i], **probes}
    actions = [ref[n]["action"] for n in names]
    s = e.s.copy() if not i else np.array(log[i - 1]["state"])
    bills = list(entry["costs"])
    ns = (
        [x["calls"] for x in log[:i]]
        + [x["calls"] for x in probes.values()]
        + [log[i]["calls"]]
    )
    assert ns == [x[0] for x in bills]
    base = entry["base"]
    values = score(e, s, i, list(e.actions) + actions, base, bills)
    assert len(values) == 17 + len(names)
    # The unmodified action must reproduce every later full control, not just its score.
    actual = base["values"][base["indices"][17]]
    assert [z[0] for z in actual["log"]] == [r["action"] for r in log[i + 1 :]]
    assert actual["event"] == f["event"]
    for j, n in enumerate(names[1:], 18):
        key = probes[n]["branch_key"]
        if key is not None:
            v = values[j]
            y = pair["branches"].get(key, actual)
            assert v["event"] == y["event"] and v["steps"] == len(y["log"]) + 1
            assert [r[0] for r in base["values"][base["indices"][j]]["log"]] == [
                r[0] for r in y["log"]
            ]
    returns = np.array([v["ret"] for v in values])
    choices = returns[:17]
    best = float(np.max(returns))
    info = int(np.ptp(returns) > TOL)
    informative = int(np.ptp(choices) > TOL)
    scores = []
    retries = []
    meta = dict(seed=c, task=t, step=i, group=group)
    for n, v in zip(names, values[17:], strict=True):
        top = int(np.argmax(ref[n]["q"]))
        scores.append(
            dict(
                **meta,
                arm=n,
                informative=info,
                distinct17=informative,
                can_succeed=int(best > 0),
                best=best,
                chosen=v["ret"],
                success=v["success"],
                unsafe=v["unsafe"],
                chosen_best=int(best - v["ret"] <= TOL),
                regret=best - v["ret"],
                lead=top,
                lead_best=int(choices.max() - choices[top] <= TOL),
                lead_regret=float(choices.max() - choices[top]),
                ties17=int(np.sum(choices >= choices.max() - TOL)),
            )
        )
    assert [x["wind"] for x in entry["repeats"]] == list(winds(c, t, i))
    for trial in entry["repeats"]:
        e.steps = i
        e.resample_future(trial["wind"])
        v = score(e, s, i, actions, trial, bills)
        for n, r in zip(names, v, strict=True):
            retries.append(dict(**meta, wind=trial["wind"], arm=n, **r))
    return scores, retries, bill(c, t, "menu_" + group, bills)

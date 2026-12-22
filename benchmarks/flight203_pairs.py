"""Verify coarse-only paths and one-command substitutions under the same wind."""

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import replay_goal
from benchmarks.flight200_cases import compare, suffix
from benchmarks.flight203_cases import rescue
from experiments.flight197_run import flags
from experiments.flight203_pairs import OPTIONS
from namp.coordinates import FineFrame
from scenarios.flight203 import Flight


def replay(data, aux, states):
    c, task, arm = data["seed"], data["task"], data["arm"]
    e = Flight(c, task)
    frame = FineFrame(*data["frame"])
    log = data["log"]
    expected = [i for i, r in enumerate(log) if flags(r)["extra"]]
    assert expected == [x["step"] for x in aux["records"]]
    assert len(aux["costs"]) == (max(expected) + 1 if expected else 0)
    bills = list(aux["costs"])
    for r, (calls, cpu) in zip(log, bills):
        costs(calls, cpu)
        assert calls == r["calls"]
    rows, menus = [], []
    for record in aux["records"]:
        t = record["step"]
        ref = log[t]
        hit = record["goal"]
        i, j = hit["iteration"], hit["level"]
        path = hit["path"]
        assert j > 0 and path["exp"][1:] == ref["paths"][i][:j]
        assert path["positive"] == ref["contacts"][i][j][0] > 0
        assert not path["root_code"]
        edges = path["goal"][1]
        xyz = frame.physical(np.array(edges[-1][0]) * (1 << np.array(path["exp"][-1])))
        assert e.event(xyz) == 1
        sim = replay_goal(e, states[t], t, frame, path, True)
        nominal = replay_goal(e, states[t], t, frame, path, False)
        strict = flags(ref)["strict"]
        meta = dict(seed=c, task=task, arm=arm, step=t + 1, strict=int(strict))
        row = dict(
            **meta,
            remaining=e.limit - t,
            dist=np.linalg.norm(e.goal - states[t][:3]),
            level=j,
            depth=len(edges),
            fits=int(t + len(edges) <= e.limit),
            path_success=int(sim["event"] == 1),
            still_success=int(nominal["event"] == 1),
            path_exact=int(sim["exact"]),
            match=sim["match"],
            path_gap=sim["miss"],
            rescue=rescue(e, states, t),
            actual=int(data["event"] == 1),
        )
        outcomes = {}
        effects = record["effects"]
        assert sorted(effects) == sorted(OPTIONS)
        fine = effects["fine"]
        assert all(len(part) == 1 for part in fine["contacts"])
        row["exclusive"] = int(
            strict and not (flags(fine)["fine"] or fine["centers"] or fine["exact"])
        )
        for key in OPTIONS:
            x = effects[key]
            result = compare(e, states[t], t, x, ref, data["event"], len(log) - t)
            bills.append([x["calls"], x["cpu"]])
            if x["branch"] is not None and tuple(x["action"]) not in outcomes:
                bills.extend(a[1:] for a in x["branch"]["log"])
            outcomes[tuple(x["action"])] = result["ret"]
            row.update(
                {
                    key + "_" + k: result[k]
                    for k in (
                        "event",
                        "change",
                        "best_change",
                        "dq",
                        "dv",
                        "better",
                        "worse",
                        "win",
                        "loss",
                        "gap",
                    )
                }
            )
            row[key + "_q_changed"] = int(result["dq"] > 1e-9)
        rows.append(row)
        if record["trials"]:
            assert strict
            returns = [
                suffix(e, states[t], t, a, trial)[2]
                for a, trial in zip(e.actions, record["trials"], strict=True)
            ]
            assert len(returns) == 17
            for trial in record["trials"]:
                bills.extend(a[1:] for a in trial["log"])
            full = data["event"] * e.gamma ** (len(log) - t)
            values = {
                "full": full,
                **{k: outcomes[tuple(effects[k]["action"])] for k in OPTIONS},
            }
            menu = returns + list(values.values())
            best = max(menu)
            entry = dict(
                **meta,
                exclusive=row["exclusive"],
                informative=int(best - min(menu) > 1e-10),
                can_succeed=int(best > 0),
                best=best,
                top17=int(returns[int(np.argmax(ref["q"]))] >= max(returns) - 1e-10),
            )
            for key, v in values.items():
                entry[key + "_best"] = int(v >= best - 1e-10)
                entry[key + "_success"] = int(v > 0)
                entry[key + "_regret"] = best - v
            menus.append(entry)
    return rows, menus, bills


def retest(root):
    from experiments.flight203_retest import CASE, STEP, WINDS
    from experiments.hover180 import read

    e = Flight(CASE, "still")
    episode = read(root / "trials" / f"{CASE}.json.gz")["still"]["post"]
    log = episode["log"]
    ref = next(r for r in episode["paired"]["records"] if r["step"] == STEP)
    test = read(root / "retest.json.gz")
    assert (
        test["full"] == log[STEP]["action"] and test["zero"] == ref["effects"]["zero"]["action"]
    )
    assert test["full"] != test["zero"]
    assert [r["seed"] for r in test["trials"]] == [0, *WINDS]
    for r in log[:STEP]:
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
    bills = test["costs"].copy()
    for n, t in bills:
        costs(n, t)
    assert len(bills) == STEP + 2
    rows = []
    for trial in test["trials"]:
        if trial["seed"]:
            e.resample_future(trial["seed"])
        row = dict(seed=CASE, step=STEP + 1, wind=trial["seed"])
        for kind in ("full", "zero"):
            branch = trial[kind]
            outcome, n, ret = suffix(e, e.s.copy(), STEP, test[kind], branch)
            bills.extend(item[1:] for item in branch["log"])
            row[kind] = outcome
            row[kind + "_steps"] = n
            row[kind + "_return"] = ret
            if not trial["seed"]:
                if kind == "full":
                    assert [x[0] for x in branch["log"]] == [
                        r["action"] for r in log[STEP + 1 :]
                    ]
                    assert outcome == episode["event"]
                else:
                    original = ref["effects"][kind]["branch"]
                    assert [x[0] for x in branch["log"]] == [a[0] for a in original["log"]]
                    assert outcome == original["event"]
        rows.append(row)
    return rows, dict(
        seed=CASE,
        task="still",
        arm="retest",
        decisions=len(bills),
        calls=sum(x[0] for x in bills),
        cpu=sum(x[1] for x in bills),
        max_calls=max(x[0] for x in bills),
        max_cpu=max(x[1] for x in bills),
    )

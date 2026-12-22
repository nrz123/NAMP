"""Reintegrate training trajectories, audit feedback positions and account for skips."""

from dataclasses import asdict

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_feedback import score_pair
from experiments.flight197 import CONFIG, DISTANCES, Flight
from experiments.flight201 import LIMITS, TEST, TRAIN, source
from experiments.hover180 import read
from namp.reliability import schedule
from namp.training import _summary


def verify(root, mode, group):
    folder = root / mode / group
    log = read(folder / "training.json.gz")
    parent = read(source(group))
    trained = read(folder / "learned.json.gz")
    assert parent["identity"] == trained["identity"] and log["mode"] == mode
    prev = _summary(parent)
    assert log["original"] == prev and log["config"] == asdict(CONFIG)
    assert [z["seed"] for z in log["episodes"]] == list(TRAIN[group])
    assert not set(TEST).intersection(TRAIN[group])
    probes, runs = [], []
    for i, z in enumerate(log["episodes"]):
        assert z["distance"] == DISTANCES[(i + (group == "b")) % 3]
        e = Flight(z["seed"], z["distance"])
        w = z["window"]
        before, after = z["info"]["before"], z["info"]["after"]
        assert before == prev and before["branches"] + 1 == after["branches"] == w["branch"]
        assert after["visits"] == before["visits"] + 2 * len(w["pairs"])
        assert after["c_updates"] == before["c_updates"] + len(w["updates"])
        prev = after
        rewards = [row["reward"] for row in w["steps"]]
        count = len(rewards)
        local = []
        interval = e.limit // CONFIG.probes
        plan = list(schedule(CONFIG, e.seed, w["branch"], CONFIG.probes))
        slots = range((w["branch"] - 1) % interval, count, interval)
        eligible = [t for t in slots if any(w["steps"][t]["paths"])]
        assert eligible == [p["step"] for p in w["pairs"]]
        meta = dict(mode=mode, group=group, seed=e.seed, distance=e.distance)
        for t, step in enumerate(w["steps"]):
            assert not e.event(e.s) and e.steps < e.limit
            for pair in w["pairs"]:
                if t != pair["step"]:
                    continue
                slot, seeds, _ = plan[t // interval]
                assert seeds == [r["seed"] for r in pair["repeats"]] and slot == pair["slot"]
                result, n = score_pair(e, rewards[t:], pair)
                positions = [
                    (a, b)
                    for a, path in enumerate(step["paths"], 1)
                    for b in range(1, len(path) + 1)
                ]
                assert positions[pair["level"]] == (result["iteration"], result["level"])
                if step["paths"][0]:
                    assert result["iteration"] == result["level"] == 1
                result["changed"] = step["action"] != pair["alt"]["actions"][0]
                local.append(dict(**meta, **result))
                count += n
            e.step(step["action"])
            assert np.array_equal(e.s, step["state"]) and step["reward"] == e.event(e.s)
        assert e.event(e.s) or e.steps == e.limit
        assert count == len(z["costs"]) and len(local) == len(w["pairs"])
        assert len(w["updates"]) == sum(r["update"] for r in local)
        for n, t in z["costs"]:
            costs(n, t)
        probes.extend(local)
        runs.append(
            dict(
                **meta,
                reached=len(slots),
                no_direction=len(slots) - len(local),
                pairs=len(local),
                updates=len(w["updates"]),
                confirmed=sum(r["confirmed"] for r in local),
                event=e.event(e.s),
                decisions=count,
                calls=sum(x[0] for x in z["costs"]),
                cpu=sum(x[1] for x in z["costs"]),
                visits=after["visits"],
                max_calls=max(x[0] for x in z["costs"]),
                max_cpu=max(x[1] for x in z["costs"]),
            )
        )
    assert _summary(trained) == prev
    return probes, runs


def feedback(root):
    pairs, runs, table = [], [], []
    for m in LIMITS:
        for g in TRAIN:
            p, r = verify(root, m, g)
            pairs.extend(p)
            runs.extend(r)
        for label in ("all", *DISTANCES, *TRAIN):

            def matches(r):
                return r["mode"] == m and label in ("all", r["distance"], r["group"])

            ps = list(filter(matches, pairs))
            seq = list(filter(matches, runs))
            stats = {
                k: sum(r[k] for r in seq)
                for k in (
                    "reached",
                    "no_direction",
                    "pairs",
                    "updates",
                    "confirmed",
                    "decisions",
                    "calls",
                    "cpu",
                )
            }
            n = len(ps)
            assert stats["pairs"] == n == stats["reached"] - stats["no_direction"]
            table.append(
                dict(
                    mode=m,
                    subset=label,
                    episodes=len(seq),
                    **stats,
                    new_visits=2 * n,
                    fallback=sum(r["iteration"] != 1 for r in ps),
                    changed=sum(r["changed"] for r in ps),
                    rate=stats["updates"] / n if n else "",
                    updates_per_million=stats["updates"] * 1e6 / stats["calls"],
                )
            )
    return dict(training=table, episodes_train=runs, pairs_train=pairs)

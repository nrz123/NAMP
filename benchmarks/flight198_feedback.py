"""Re-integrate training rollouts and measure label stability and yield per budget."""

from copy import deepcopy
from dataclasses import asdict
from statistics import mean

import numpy as np

from benchmarks.flight197_verify import branch, costs
from experiments.flight198 import CONFIG, DISTANCES, MODES, STREAMS, TEST, TRAIN, read, source
from namp.reliability import combine, schedule
from namp.training import _summary
from namp.trajectory import contrast
from scenarios.flight197 import Flight


def sign(x):
    return int(np.sign(x)) if abs(x) > CONFIG.rank_min else 0


def score_pair(e, main, pair):
    i = e.steps

    def gap(x, y):
        return contrast(x, y, e.limit - i, e.gamma, CONFIG.window)[-1]

    obs = gap(main, branch(e, pair["alt"]))
    assert obs == pair["observed"] and len(pair["repeats"]) == CONFIG.comparisons - 1 == 1
    rep = pair["repeats"][0]
    other = deepcopy(e)
    other.resample_future(rep["seed"])
    x = branch(other, rep["main"])
    y = branch(other, rep["alt"])
    future = gap(x, y)
    assert future == rep["gap"]
    assert combine([obs, future]) == (pair["gap"], pair["reliability"])
    assert pair["direction"] != pair["alternative"]
    info = dict(
        step=i + 1,
        iteration=pair["iteration"],
        level=pair["depth"],
        separation=sum(abs(np.subtract(pair["direction"], pair["alternative"]))),
        obs=obs,
        retest=future,
        gap=pair["gap"],
        confidence=pair["reliability"],
        update=bool(sign(pair["gap"]) and pair["reliability"] > 0),
        confirmed=sign(obs) == sign(future) != 0,
        opposite=sign(obs) * sign(future) < 0,
        single=bool(sign(obs)) != bool(sign(future)),
        success_flip=(main[-1] == 1) != (pair["alt"]["rewards"][-1] == 1),
        retest_flip=(x[-1] == 1) != (y[-1] == 1),
    )
    steps = len(pair["alt"]["actions"]) + len(x) + len(y)
    return info, steps


def verify(root, mode, g):
    folder = root / mode / g
    log = read(folder / "training.json.gz")
    parent = read(source(g))
    trained = read(folder / "learned.json.gz")
    assert parent["identity"] == trained["identity"] and log["mode"] == mode
    prev = _summary(parent)
    assert log["original"] == prev and log["config"] == asdict(CONFIG)
    assert [z["seed"] for z in log["episodes"]] == list(TRAIN[g])
    assert not set(TEST).intersection(TRAIN[g])
    probes = []
    runs = []
    for i, z in enumerate(log["episodes"]):
        assert z["distance"] == DISTANCES[(i + (g == "b")) % 3]
        e = Flight(z["seed"], z["distance"])
        w = z["window"]
        before = z["info"]["before"]
        after = z["info"]["after"]
        assert before == prev and before["branches"] + 1 == after["branches"] == w["branch"]
        assert after["visits"] == before["visits"] + 2 * len(w["pairs"])
        assert after["c_updates"] == before["c_updates"] + len(w["updates"])
        prev = after
        rewards = [row["reward"] for row in w["steps"]]
        count = len(rewards)
        local = []
        plan = list(schedule(CONFIG, e.seed, w["branch"], CONFIG.probes))
        meta = dict(mode=mode, group=g, seed=e.seed, distance=e.distance)
        for t, step in enumerate(w["steps"]):
            assert not e.event(e.s) and e.steps < e.limit
            for pair in w["pairs"]:
                if t != pair["step"]:
                    continue
                slot, seeds, _ = plan[t // (e.limit // CONFIG.probes)]
                assert seeds == [r["seed"] for r in pair["repeats"]] and slot == pair["slot"]
                result, n = score_pair(e, rewards[t:], pair)
                if mode != "standard":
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
                pairs=len(local),
                updates=len(w["updates"]),
                confirmed=sum(r["confirmed"] for r in local),
                event=e.event(e.s),
                decisions=count,
                calls=sum(x[0] for x in z["costs"]),
                cpu=sum(x[1] for x in z["costs"]),
                visits=after["visits"],
            )
        )
    assert _summary(trained) == prev
    return probes, runs


def boot(runs):
    # The same training episode is paired across schedules. Resample within
    # distance and stream. Inter-episode dependence is not removed by this.
    rng = np.random.default_rng(198)
    seeding = np.arange(36).reshape(12, 3).T
    ix = np.concatenate(
        [rng.choice(ids + offset, (10000, 12)) for offset in (0, 36) for ids in seeding], axis=1
    )
    rates = {}
    for m in MODES:
        seq = [r for r in runs if r["mode"] == m]
        raw = np.array([[r[k] for k in ("pairs", "updates", "confirmed")] for r in seq])
        counts = raw[ix].sum(axis=1)
        rates[m] = counts[:, 1:] / counts[:, :1]
    for base, new in (("standard", "first"), ("standard", "apart"), ("first", "apart")):
        for i, k in enumerate(("update", "confirmed")):
            lo, hi = np.quantile((rates[new][:, i] - rates[base][:, i]) * 100, [0.025, 0.975])
            yield dict(left=new, right=base, metric=k, lo_pp=lo, hi_pp=hi)


def feedback(root):
    pairs = []
    runs = []
    for m in MODES:
        for g in STREAMS:
            p, r = verify(root, m, g)
            pairs.extend(p)
            runs.extend(r)
    table = []
    for m in MODES:
        for label in ("all", *DISTANCES, *STREAMS):

            def matches(r):
                return r["mode"] == m and label in ("all", r["distance"], r["group"])

            ps = list(filter(matches, pairs))
            seq = list(filter(matches, runs))
            n = len(ps)
            up = sum(r["update"] for r in ps)
            pos = sum(r["confirmed"] for r in ps)
            calls = sum(r["calls"] for r in seq)
            cpu = sum(r["cpu"] for r in seq)
            table.append(
                dict(
                    mode=m,
                    subset=label,
                    episodes=len(seq),
                    pairs=n,
                    separation=mean(float(r["separation"]) for r in ps),
                    **{
                        k: sum(r[k] for r in ps)
                        for k in (
                            "changed",
                            "single",
                            "opposite",
                            "success_flip",
                            "retest_flip",
                        )
                    },
                    updates=up,
                    confirmed=pos,
                    rate=up / n,
                    stable_rate=pos / n,
                    decisions=sum(r["decisions"] for r in seq),
                    calls=calls,
                    cpu=cpu,
                    updates_per_million=up * 1e6 / calls,
                    updates_per_100s=up * 100 / cpu,
                )
            )
    return dict(
        training=table,
        episodes_train=runs,
        pairs_train=pairs,
        sampling_intervals=list(boot(runs)),
    )

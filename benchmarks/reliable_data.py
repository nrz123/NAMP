"""独立核验 R161 的轨迹、训练归因、冻结运行和存档连续性。"""

from dataclasses import asdict
from math import fsum, isclose
from shutil import copyfile

import numpy as np

from benchmarks.flight_trials import check_state
from benchmarks.ranking import check_trace, differences
from experiments.diverse import _save, read
from experiments.input_grid import TASK_ORDER
from experiments.reliable import ARMS, CFG, PHASES, TASKS, TEST, TRAIN, source
from experiments.reliable_probes import CASES
from namp.reliability import schedule
from namp.training import _digest, _summary


def pack(folder, run, probes):
    folder.mkdir(parents=True, exist_ok=True)
    copyfile(run / "config.json.gz", folder / "config.json.gz")
    for g in TRAIN:
        for t in TASKS:
            for arm in ARMS:
                end = source(folder, t, g, arm)
                end.parent.mkdir(parents=True, exist_ok=True)
                for name in ("learner.json.gz", "train.json.gz"):
                    copyfile(source(run, t, g, arm).with_name(name), end.with_name(name))
    _save(
        folder / "tests.json.gz",
        [
            read(run / f"{phase}_{g}_{t}_{c}.json.gz")
            for c in TEST
            for t in TASKS
            for g in TRAIN
            for phase in PHASES
        ],
    )
    _save(
        folder / "probes.json.gz",
        [read(probes / f"{t}_{c}.json.gz") for c in CASES for t in TASK_ORDER],
    )


def verify_main(env, steps, log):
    """核对真实动作路径。额外方向试算在副本上独立计费。"""
    assert steps
    rounds = priors = 0
    for s in steps:
        check_state(env, s)
        assert s["reward"] == (env.event(env.s) or env.waypoint_reward(env.s))
        paths = s["paths"]
        assert (
            CFG.value_iterations
            <= len(paths)
            <= CFG.value_iterations + CFG.root_extra_iterations
        )
        assert all(0 < len(p) < CFG.max_scales for p in paths)
        rounds += len(paths)
        priors += sum(map(len, paths))
    assert env.event(env.s) or env.steps == env.limit
    m = log["metrics"]
    assert rounds == m["complete_iterations"] == m["direction_searches"]
    assert priors == m["prior_calls"]
    assert log["calls"] == CFG.warmup + len(env.actions) + m["oracle_samples"]
    assert not any(
        m.get(k) for k in ("calibration_calls", "bound_checks", "verification_calls")
    )
    return fsum(env.gamma**i * s["reward"] for i, s in enumerate(steps, 1))


def replay(make, c, steps, j, branch, seed=None):
    """从真实前缀重放。独立按新种子生成未来序列，不调用训练时的重采样函数。"""
    env = make(c)
    for s in steps[:j]:
        check_state(env, s)
    if seed is not None:
        env.noise[j:] = np.random.default_rng(seed).choice(
            env.shocks, env.limit - j, p=env.probabilities
        )
    check_trace(env, branch)


def validate_pair(t, c, steps, pair, plan):
    j = pair["step"]
    make = TASKS[t][0]
    paths = steps[j]["paths"]
    choices = [
        (i, k + 1, np.subtract(x, path[k - 1] if k else np.zeros(len(x))).tolist())
        for i, path in enumerate(paths, 1)
        for k, x in enumerate(path)
    ]
    i, level, direction = choices[pair["level"]]
    assert direction == pair["direction"] and direction != pair["alternative"]
    alt = pair["alt"]
    replay(make, c, steps, j, alt)
    h, d = differences(
        [s["reward"] for s in steps[j:]], alt["rewards"], make.limit - j, make.gamma
    )
    assert h == pair["horizons"]
    np.testing.assert_allclose(d, pair["gaps"], rtol=0, atol=1e-13)
    observed = pair.get("observed", pair["gap"])
    assert abs(np.mean(d) - observed) < 1e-13
    gaps = [observed]
    calls = alt["calls"]
    if plan is not None:
        slot, seeds, _ = plan
        assert (i, level) == (pair["iteration"], pair["depth"]) and slot == pair["slot"]
        assert len(seeds) == len(set(seeds)) == CFG.comparisons - 1
        for r, z in zip(pair["repeats"], seeds, strict=True):
            assert z == r["seed"]
            for name, expected in (("main", steps[j]["action"]), ("alt", alt["actions"][0])):
                q = r[name]
                replay(make, c, steps, j, q, z)
                assert q["actions"][0] == expected
                calls += q["calls"]
            _, diff = differences(
                r["main"]["rewards"], r["alt"]["rewards"], make.limit - j, make.gamma
            )
            assert abs(np.mean(diff) - r["gap"]) < 1e-13
            gaps.append(r["gap"])
    gap = fsum(gaps) / len(gaps)
    assert gap == pair["gap"]
    confidence = pair.get("reliability", 1.0)
    if plan is not None:
        variance = np.var(gaps)
        expected = gap**2 / (gap**2 + variance) if any(gaps) else 0.0
        assert isclose(expected, confidence, abs_tol=1e-12)
    valid = abs(gap) > CFG.rank_min
    return dict(
        step=j,
        iteration=i,
        level=level,
        priority=int(i <= 2 and level == 1),
        count=len(gaps),
        observed=observed,
        retest1=gaps[1] if plan else None,
        retest2=gaps[2] if plan else None,
        entries=pair.get("entries"),
        gap=gap,
        confidence=confidence,
        conflict=int(min(gaps) < -CFG.rank_min and max(gaps) > CFG.rank_min),
        reversed=int(valid and abs(observed) > CFG.rank_min and gap * observed < 0),
        active=int(valid),
        calls=calls,
    )


def checkpoint(folder, t, g, arm):
    """核对旧树的历史条目仍在，数出实际有过回报或访问更新的节点。"""
    before = read(source(folder, t, g, "before"))
    after = read(source(folder, t, g, arm))
    events = nonzero = 0
    assert len(after["tree"]) >= len(before["tree"])
    for k, node in enumerate(after["tree"]):
        if k < len(before["tree"]):
            old = before["tree"][k]
            assert node[:3] == old[:3] and node[5:] == old[5:]
            assert np.all(np.asarray(node[3]) >= old[3])
            events += int(node[3] != old[3])
            nonzero += int(node[4] != old[4])
        else:
            events += int(any(node[3]))
            nonzero += int(any(node[4]))
    changes = [np.subtract(after["weights"][k], v) for k, v in before["weights"].items()]
    return dict(
        task=t,
        stream=g,
        arm=arm,
        start=_digest(before),
        end=_digest(after),
        updates_before=before["updates"],
        updates_after=after["updates"],
        weight_distance=float(np.sqrt(sum(np.square(x).sum() for x in changes))),
        nodes_before=len(before["tree"]),
        nodes_after=len(after["tree"]),
        visited=events,
        returns_changed=nonzero,
    )


def training(folder, t, g, arm):
    end = source(folder, t, g, arm)
    prev = _summary(read(source(folder, t, g, "before")))
    yield from training_rows(
        t, g, arm, prev, TRAIN[g], read(end.with_name("train.json.gz")), end
    )


def training_rows(t, g, arm, prev, cases, logs, end):
    """核对相邻回合、轨迹、对照和末态。长程续训使用同一套检查。"""
    for c, log in zip(cases, logs, strict=True):
        info = log["training"]
        assert info["loaded"] and info["before"] == prev
        post = info["after"]
        (w,) = log["windows"]
        assert prev["branches"] + 1 == post["branches"] == w["branch"]
        env = TASKS[t][0](c)
        total = verify_main(env, w["steps"], log)
        assert env.steps == log["steps"] and env.event(env.s) == log["event"]
        start = prev["branches"] % (env.limit // CFG.probes)
        ids = [start + i * env.limit // CFG.probes for i in range(CFG.probes)]
        assert [x["step"] for x in w["pairs"]] == [i for i in ids if i < env.steps]
        plans = list(schedule(CFG, c, w["branch"], CFG.probes))
        updates = iter(w["updates"])
        pairs = []
        for index, p in enumerate(w["pairs"]):
            plan = plans[index] if arm == "reliable" else None
            a = validate_pair(t, c, w["steps"], p, plan)
            value = 0.0
            if a["active"]:
                upd = next(updates)
                assert upd["kind"] == "trajectory_rank" and np.isfinite(upd["loss"])
                value = upd["weight"]
                scale = abs(a["gap"]) / (abs(a["gap"]) + CFG.rank_scale) * a["confidence"]
                if plan is not None:
                    assert value == scale * (0.25 if p["entries"] == 1 else 1.0)
                else:
                    assert value in (scale, 0.25 * scale)
            pairs.append(dict(task=t, stream=g, case=c, arm=arm, weight=value, **a))
        assert next(updates, None) is None
        n = len(pairs)
        m = log["metrics"]
        assert n == m.get("pairs", 0) and m.get("pair_calls", 0) == sum(
            a["calls"] for a in pairs
        )
        assert abs(post["visits"] - prev["visits"] - 2 * n) < 1e-8
        assert abs(post["returns"] - prev["returns"]) < 1e-8
        assert (
            len(w["updates"])
            == post["c_updates"] - prev["c_updates"]
            == sum(a["active"] for a in pairs)
        )
        if not w["updates"]:
            assert prev["c_sha256"] == post["c_sha256"]
        yield (
            dict(
                task=t,
                stream=g,
                case=c,
                arm=arm,
                steps=env.steps,
                success=int(not log["event"]),
                discounted=total,
                pairs=n,
                updates=len(w["updates"]),
                calls=log["calls"],
                pair_calls=m.get("pair_calls", 0),
                checkpoint=post["state_sha256"],
            ),
            pairs,
        )
        prev = post
    assert prev == _summary(read(end))


def episodes(folder):
    assert asdict(CFG) == read(folder / "config.json.gz")
    ids = [(c, t, g, k) for c in TEST for t in TASKS for g in TRAIN for k in PHASES]
    hashes = {
        (t, g, k): _digest(read(source(folder, t, g, k)))
        for t in TASKS
        for g in TRAIN
        for k in PHASES
    }
    for (c, t, g, k), r in zip(ids, read(folder / "tests.json.gz"), strict=True):
        assert (c, t, g, k) == (r["case"], r["task"], r["stream"], r["phase"])
        assert r["source"] == hashes[t, g, k]
        env = TASKS[t][0](c)
        total = verify_main(env, r["steps"], r)
        yield (
            dict(
                task=t,
                stream=g,
                case=c,
                phase=k,
                success=int(not env.event(env.s)),
                discounted=total,
                steps=env.steps,
                calls=r["calls"],
                priors=r["metrics"]["prior_calls"],
                hits=r["metrics"].get("restored_puct_context_hits", 0),
            ),
            r["steps"],
        )

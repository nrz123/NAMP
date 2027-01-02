"""Audit R250 from raw decisions, offline physical replay and matched control histories."""

import argparse
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight247_summary as historical
from benchmarks import flight248_summary as tab
from benchmarks import flight249_summary as old
from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_summary import read
from benchmarks.flight242_costs import cost_interval
from benchmarks.flight246_summary import starts
from benchmarks.flight248_flips import compare
from benchmarks.flight249 import designs as standard
from benchmarks.flight250 import ARMS, COLUMNS, NAMP, SCOPES, cases, designs, flight
from experiments.flight203 import Limited
from namp.risk_discovery import horizon
from scenarios.flight250 import DriftFlight

REFS = ("R249", "R250L", "CEM8", "CEM")


def inspect(env, row, z, g, arm):
    d, spread = g.geometry(env.s)
    np.testing.assert_allclose(
        [d, spread, g.rho], [z["distance"], z["spread"], read(row)["rho"]], rtol=0, atol=1.0e-10
    )
    base = tuple(z["limits"]) if z["limits"] else None
    final = horizon(base, d, spread, g.rho, z["extra"]) if arm == "R250" else base
    assert (list(final) if final else None) == z["final"]
    caps = [base, base] + [final] * (int(row["iterations"]) - 2)
    return old.verify(env, row, z, guidance=g, caps=caps)


def check_scenario(key, cls):
    name, s, t = key
    envs = dict(standard())
    walls = name.startswith(("ar", "gust"))
    if name.endswith("-1"):
        check_pair(cls, envs[name[:-2] + "+1"], s, t)
    env = cls(s, t)
    reference = (envs["slot" + name[-2:]] if walls else Limited)(s, t)
    np.testing.assert_array_equal(env.s, reference.s)
    np.testing.assert_array_equal(
        env.goal, (1.25 if name.startswith("far") else 1.0) * reference.goal
    )
    if walls:
        np.testing.assert_array_equal(env.centers, reference.centers)
    if name.startswith("ar"):
        np.testing.assert_array_equal(env.wind[0], 3 * reference.wind[0])
        np.testing.assert_allclose(
            env.wind[1:] - 0.65 * env.wind[:-1],
            3 * np.sqrt(1 - 0.65**2) * reference.wind[1:],
            rtol=0,
            atol=1e-14,
        )
    else:
        np.testing.assert_array_equal(env.wind, (3 if walls else 2) * reference.wind)


def matched(key, seq, pair):
    """Match the two arms using the same residual model up to first full search."""
    for a, b in zip(seq["R250L"], seq["R250"]):
        if a["cut"] or b["cut"]:
            break
        assert a["full"] == b["full"]
        if not int(a["full"]):
            paired.same_history(a, b, ("arm",))
            continue
        x, y = [read(r).get("discovery") for r in (a, b)]
        assert bool(x) == bool(y)
        if x:
            shared = set(x) - {"levels", "final"}
            assert set(x) == set(y) and all(x[k] == y[k] for k in shared)
            assert x["levels"][:2] == y["levels"][:2]
        expanded = bool(x and x["final"] != y["final"])
        if not expanded and not pair["cut"]:
            assert not pair["action_step"]
        u, v = read(a), read(b)
        r = dict(
            target_change=int(u.get("target") != v.get("target")),
            root_score_change=int(u.get("root_q") != v.get("root_q")),
            pool_change=int(a["digest"] != b["digest"]),
            feedback_change=int(a["policy"] != b["policy"]),
            span_gain=round(v["span"] - u["span"], 8),
            scene=key[0],
            seed=key[1],
            task=key[2],
            step=a["step"],
            expanded=int(expanded),
            changed=int(a["action"] != b["action"]),
            action_step=pair["action_step"],
            gain=pair["gain"],
            cut=pair["cut"],
            evaluated=x["count"] + x["extra"] if x else 0,
            hits=len(x["hits"]) if x else 0,
            distance=x["distance"] if x else "",
            spread=x["spread"] if x else "",
            rho=read(a)["rho"],
        )
        for u in (a, b):
            arm = u["arm"]
            for k in (
                "calls",
                "cpu",
                "face_calls",
                "fine_calls",
                "iterations",
                "coarse_graphs",
                "fine05",
                "coarse05",
                "coarse_goal",
                "witness_decisions",
                "action",
            ):
                r[arm + "_" + k] = u[k]
            r[arm + "_graph_ns"] = read(u)["engine"][0]
            r[arm + "_span"] = read(u)["span"]
        return [r]
    return []


def checked(item):
    key, seq = item
    cls = dict(designs())[key[0]]
    check_scenario(key, cls)
    results = {}
    for a in ARMS:
        options = dict(guidance=DriftFlight, inspect=inspect) if a in ("R250L", "R250") else {}
        results[a] = old.episode(key, cls, a, seq[a], **options)
    pairs = [paired.compare(key, a, "R250", seq, results) for a in REFS]
    drift = paired.compare(key, "R249", "R250L", seq, results)
    first = matched(key, seq, pairs[1])
    flips = []
    for r in (*pairs[:2], drift):
        if r["cut"] or not r["gain"]:
            continue
        z = compare(r, {(*key, a): seq[a] for a in NAMP}, scopes=SCOPES, environments=designs)
        for a, b in ((r["reference"], "ref"), (r["comparison"], "target")):
            for k in list(z):
                if k.startswith(a + "_"):
                    z[b + k[len(a) :]] = z.pop(k)
        flips.append(dict(reference=r["reference"], comparison=r["comparison"], **z))
    return list(results.values()), pairs, first, flips, [drift]


def analyze(data, keys, out, workers):
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    jobs = [(k, {a: data[(*k, a)] for a in ARMS}) for k in keys]
    if workers == 1:
        parts = list(map(checked, jobs))
    else:
        with get_context("fork").Pool(workers) as pool:
            parts = pool.map(checked, jobs, chunksize=4)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for i, name in enumerate(("episodes", "pairs", "first_full", "flips", "drift_pairs")):
        rows = [r for part in parts for r in part[i]]
        if rows:
            write(out / (name + ".csv"), rows)
        records.append(rows)
    return records


def forecasts():
    """Score exogenous inputs once per seed over all 16 steps, even after termination."""
    envs = dict(designs())
    for name, seeds in SCOPES:
        scene = next(scene for i in range(8) for scene, _, s, _, _ in cases(i) if s in seeds)
        errors = []
        estimates = []
        for seed in seeds:
            env = envs[scene](seed, "forward")
            g = DriftFlight(env)
            g.observe(env.s, None)
            zero = np.zeros_like(env.s)
            cost = np.zeros(2)
            for kick in env.wind[: env.limit]:
                prediction = g.sequence(env.s, 3).mean(axis=0)[0]
                estimates.append(g.rho)
                cost += [kick @ kick, (kick - prediction) @ (kick - prediction)]
                observed = zero.copy()
                observed[6:9] = kick
                g.observe(observed, zero)
            errors.append(cost / env.limit)
        pct, lo, hi = cost_interval(errors)
        a, b = np.mean(errors, axis=0)
        yield dict(
            scope=name,
            seeds=len(seeds),
            steps=len(estimates),
            mean_rho=np.mean(estimates),
            zero_mse=a,
            conditional_mse=b,
            pct=pct,
            lo=lo,
            hi=hi,
        )


def save_traces(data, out, *, scopes=SCOPES):
    partitioned = defaultdict(list)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        group, seeds = next((k, x) for k, x in scopes if seed in x)
        index = (seed - seeds.start) // 32
        partitioned[f"{group}_{scene}_{arm}_{index}"].extend(seq)
    (out / "traces").mkdir(exist_ok=True)
    for file, seq in partitioned.items():
        write(out / "traces" / (file + ".csv"), seq)


def audit(data, out, workers, folder, root):
    now = starts(cases)
    assert len(now) == 352 and now.isdisjoint(
        starts(old.cases)
        | starts(old.previous)
        | starts(tab.previous)
        | starts(tab.confirmation)
    )
    keys = sorted((n, s, t) for i in range(8) for n, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 704
    episodes, pairs, first, _, drift = analyze(data, keys, out, workers)
    tab.summarize(
        out,
        episodes,
        pairs,
        data,
        scopes=SCOPES,
        arms=ARMS,
        refs=REFS,
        target="R250",
        namp=NAMP,
        fields=old.FIELDS,
    )
    old.first_table(first, out, scopes=SCOPES, arms=("R250L", "R250"))
    write(out / "wind.csv", list(forecasts()))
    write(
        out / "drift_contrasts.csv",
        [
            historical.differences(name, [r for r in drift if r["seed"] in seeds])
            for name, seeds in SCOPES
        ],
    )
    save_traces(data, out)
    affected = interruptions(data)
    if affected:
        if root:
            tab.retry(root, affected, folder, arms=ARMS, environments=designs, rollout=flight)
        groups = trials(folder.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        _, again, _, _, _ = analyze(groups, affected, out / "recheck", 1)
        clean = [r for r in pairs if (r["scene"], r["seed"], r["task"]) not in affected] + again
        write(
            out / "sensitivity.csv",
            [
                historical.differences(
                    name, [r for r in clean if r["seed"] in seeds and r["reference"] == ref]
                )
                for name, seeds in SCOPES
                for ref in REFS
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--recheck", type=Path)
    mode.add_argument("--retry-root", type=Path)
    args = ap.parse_args()
    audit(
        trials(args.folder.glob("*.csv"), COLUMNS),
        args.output,
        args.workers,
        args.recheck or args.output / "recheck",
        args.retry_root,
    )

"""Recompute R249 from executed actions, independent candidate rollout and paired logs."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight247_summary as historical
from benchmarks import flight248_summary as prior
from benchmarks import flight248_support as retained
from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_summary import action, read
from benchmarks.flight242_costs import cost_interval
from benchmarks.flight246_summary import starts
from benchmarks.flight247_failures import describe
from benchmarks.flight248 import cases as previous
from benchmarks.flight248_flips import compare
from benchmarks.flight249 import ARMS, COLUMNS, NAMP, SCOPES, cases, designs, flight
from experiments.flight203 import Limited
from namp.adaptive_discovery import arrival_score, resolution
from namp.deadline import guarded_recovery
from namp.rolling_recovery import programs
from scenarios.flight248 import PassageFlight

REFS = ("R248", "CEM8", "CEM")
RANGES = np.array([5, 5, 1, 1.5, 1.5, 1, 8, 8, 4, 8, 8, 4])
COUNTS = (
    "first_cpu first_calls first_late first_graph first_faces later_full_cpu later_full_calls "
    "later_graph later_late preview_count preview_cost clear tight_hit unresolved supplemental "
    "replacements preview_hits"
).split()
FIELDS = (*prior.FIELDS, *COUNTS)


def evidence(env, g, options):
    """Independently advance every unique policy, including all reported misses."""
    x = env.s.copy()
    states = np.repeat(x[None], len(options), axis=0)
    live = list(range(len(options)))
    gap = np.ones(len(options))
    left = env.limit - env.steps
    hits = {}
    for i in range(left):
        actions = [options[k].action(g, states[k], i) for k in live]
        states[live] = env.predict_many(states[live], actions)
        keep = []
        for k in live:
            y = states[k]
            outcome = env.event(y)
            if outcome < 0 or np.any(np.abs(env.feat(y) - env.feat(x)) > RANGES):
                continue
            gap[k] = min(gap[k], g.clearance(y))
            if outcome == 1:
                hits[k] = (float(gap[k]), left - i - 1, float(g.margin(y)))
            elif i + 1 < options[k].remaining:
                keep.append(k)
        live = keep
        if not live:
            break
    return hits


def verify(env, row, z, *, guidance=None, caps=None):
    left = env.limit - env.steps
    g = guidance or PassageFlight(env)
    policies = list(dict.fromkeys(guarded_recovery(left, (-1, 1))))
    n = len(policies)
    assert n == z["count"] and z["calls"] <= int(row["repair_calls"])
    section = g.section(env.s, left)
    if z["extra"]:
        policies.extend(dict.fromkeys(programs(left, section[3], 0.0)))
    assert z["extra"] == len(policies) - n
    assert 0 <= z["calls"] <= left * len(policies)
    hits = evidence(env, g, policies)
    assert [r[0] for r in z["hits"]] == sorted(hits)
    for k, *v in z["hits"]:
        np.testing.assert_allclose(hits[k], v, atol=1e-9, rtol=0)
    more = bool(
        section and not any(gap >= 0.12 and s for i, (gap, s, _) in hits.items() if i < n)
    )
    assert more == bool(z["extra"])
    failed = [i for i in range(n) if i not in hits]

    def rank(i):
        gap, s, m = hits[i]
        return -arrival_score(left - s, gap, m, left)

    best = sorted([i for i in sorted(hits) if i >= n], key=rank)[:2]
    swaps = [[i, j - n] for i, j in zip(failed, best)]
    assert swaps == z["replaced"]
    selected = set(range(n)) | {n + j for _, j in swaps}
    limits = resolution([hits[k] for k in selected if k in hits])
    assert (list(limits) if limits else None) == z["limits"]
    assert len(z["levels"]) == int(row["iterations"]) >= 3
    assert sum(map(len, z["levels"])) == int(row["coarse_graphs"])
    if caps is None:
        caps = [limits] * len(z["levels"])
    for sizes, cap in zip(z["levels"], caps, strict=True):
        level_count, nodes = (cap[0], cap[2]) if cap else (3, 18)
        assert 1 <= len(sizes) <= level_count and all(1 <= s <= 1 + nodes for s in sizes)
    if limits and limits[2] == 1:
        assert len(z["levels"]) == 3
    return ("clear" if limits[2] == 1 else "tight_hit") if limits else "unresolved"


def parts(rows):
    groups = []
    for r in rows:
        if not r["cut"] and r["full"] == "1":
            groups.append(
                (
                    float(r["cpu"]),
                    int(r["calls"]),
                    int(r["face_calls"]),
                    read(r)["engine"][0] / 1e9,
                )
            )
    out = Counter()
    for i, (cpu, calls, faces, graph) in enumerate(groups):
        if i:
            out.update(
                later_full_cpu=cpu,
                later_full_calls=calls,
                later_graph=graph,
                later_late=int(cpu > 0.15),
            )
        else:
            out.update(
                first_cpu=cpu,
                first_calls=calls,
                first_late=int(cpu > 0.15),
                first_graph=graph,
                first_faces=faces,
            )
    return out


def episode(key, cls, arm, rows, *, guidance=None, inspect=None, review=None):
    adaptive = arm == "R249" or guidance is not None
    if not adaptive:
        item = prior.episode(key, cls, arm, rows)
    else:
        item = historical.audit_episode(key, cls, "R247", rows)
        item["arm"] = arm
        item.update(
            retained.support(
                key,
                cls,
                arm,
                rows,
                score=arrival_score,
                expected_arm=arm,
                guidance=guidance,
                review=review,
            )
        )
        other = describe(rows)
        item.update(
            exposed=int(other["full"] > 0),
            verified_steps=other["verified_steps"],
            missing_run=int(other["first_two_misses"] > 0),
            unsupported_tail=other["unsupported_tail"],
        )
    if arm in NAMP or adaptive:
        c = parts(rows)
        if adaptive:
            env = cls(key[1], key[2])
            env.ceiling = 8000
            seen = False
            g = guidance(env) if guidance else None
            predicted = None
            for r in rows:
                if r["cut"]:
                    break
                if g and not seen:
                    g.observe(env.s, predicted)
                z = read(r).get("discovery")
                assert bool(z) == (not seen and int(r["full"]) and env.limit - env.steps >= 4)
                if z:
                    tier = inspect(env, r, z, g, arm) if inspect else verify(env, r, z)
                    c.update(
                        preview_count=1,
                        preview_cost=z["calls"],
                        supplemental=int(z["extra"] > 0),
                        replacements=len(z["replaced"]),
                        preview_hits=len(z["hits"]),
                    )
                    c[tier] += 1
                seen |= bool(int(r["full"]))
                if g and not seen:
                    predicted = env.predict_many([env.s.copy()], [action(r)])[0]
                env.step(action(r))
        item.update({k: c[k] for k in COUNTS})
    return {k: item.get(k, "") for k in (*prior.LABELS, *FIELDS)}


def checked(item):
    key, seq = item
    name, s, t = key
    envs = dict(designs())
    cls = envs[name]
    if name.endswith("-1"):
        check_pair(cls, envs[name[:-2] + "+1"], s, t)
    if name.startswith(("ar", "gust")) or name in ("offset", "weave"):
        current = cls(s, t)
        walls = name.startswith(("ar", "gust"))
        baseline = (envs["slot" + name[-2:]] if walls else Limited)(s, t)
        for k in ("s", "goal", "centers") if walls else ("s", "goal"):
            np.testing.assert_array_equal(getattr(current, k), getattr(baseline, k))
        if name.startswith("ar"):
            np.testing.assert_array_equal(current.wind[0], 3 * baseline.wind[0])
            np.testing.assert_allclose(
                current.wind[1:] - 0.65 * current.wind[:-1],
                3 * np.sqrt(1 - 0.65**2) * baseline.wind[1:],
                rtol=0,
                atol=1e-14,
            )
        else:
            np.testing.assert_array_equal(current.wind, (3 if walls else 2) * baseline.wind)
    results = {a: episode(key, cls, a, seq[a]) for a in ARMS}
    pairs = [paired.compare(key, a, "R249", seq, results) for a in REFS]
    initial = []
    for a, b in zip(seq["R248"], seq["R249"]):
        if a["cut"] or b["cut"]:
            break
        assert a["full"] == b["full"]
        if int(a["full"]):
            z = read(b).get("discovery")
            tier = next(
                (k for k in ("clear", "tight_hit", "unresolved") if results["R249"][k]), "late"
            )
            record = dict(
                scene=name,
                seed=s,
                task=t,
                step=a["step"],
                tier=tier,
                changed=int(a["action"] != b["action"]),
                gain=pairs[0]["gain"],
                evaluated=z["count"] + z["extra"] if z else 0,
                preview_cost=z["calls"] if z else 0,
                preview_hits=len(z["hits"]) if z else 0,
            )
            for u in (a, b):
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
                    record[u["arm"] + "_" + k] = u[k]
                record[u["arm"] + "_graph_ns"] = read(u)["engine"][0]
                record[u["arm"] + "_span"] = read(u)["span"]
            initial.append(record)
            break
        paired.same_history(a, b, ("arm",))
    flips = []
    if pairs[0]["gain"] and not pairs[0]["cut"]:
        flips.append(
            compare(
                pairs[0], {(*key, a): seq[a] for a in NAMP}, scopes=SCOPES, environments=designs
            )
        )
    return list(results.values()), pairs, initial, flips


def analyze(data, keys, out, workers):
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    tasks = [(k, {a: data[(*k, a)] for a in ARMS}) for k in keys]
    if workers == 1:
        parts = list(map(checked, tasks))
    else:
        with get_context("fork").Pool(workers) as pool:
            parts = pool.map(checked, tasks, chunksize=4)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for j, name in enumerate(("episodes", "pairs", "first_full", "flips")):
        rows = [r for part in parts for r in part[j]]
        records.append(rows)
        if rows:
            write(out / (name + ".csv"), rows)
    return records[:3]


def first_table(rows, out, *, scopes=SCOPES, arms=NAMP):
    measurements = []
    for name, seeds in scopes:
        items = [r for r in rows if r["seed"] in seeds]
        if not items:
            continue
        for metric in (
            "calls",
            "cpu",
            "graph_ns",
            "face_calls",
            "coarse05",
            "span",
            "coarse_graphs",
        ):
            block = Counter()
            for r in items:
                for arm in arms:
                    block[r["seed"], arm] += float(r[arm + "_" + metric])
            pct, lo, hi = cost_interval([[block[s, a] for a in arms] for s in seeds])
            x, y = [np.array([float(r[a + "_" + metric]) for r in items]) for a in arms]
            measurements.append(
                dict(
                    scope=name,
                    n=len(items),
                    metric=metric,
                    before=x.mean(),
                    after=y.mean(),
                    p95_before=np.quantile(x, 0.95),
                    p95_after=np.quantile(y, 0.95),
                    pct=pct,
                    lo=lo,
                    hi=hi,
                )
            )
    if measurements:
        write(out / "first_costs.csv", measurements)


def audit(data, out, workers, folder, root):
    now = starts(cases)
    assert len(now) == 400 and now.isdisjoint(
        starts(previous) | starts(prior.previous) | starts(prior.confirmation)
    )
    keys = sorted((name, s, t) for i in range(8) for name, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 864
    episodes, pairs, first = analyze(data, keys, out, workers)
    prior.summarize(
        out,
        episodes,
        pairs,
        data,
        scopes=SCOPES,
        arms=ARMS,
        refs=REFS,
        target="R249",
        namp=NAMP,
        fields=FIELDS,
    )
    first_table(first, out)
    partitioned = defaultdict(list)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        group, seeds = next((k, x) for k, x in SCOPES if seed in x)
        index = (seed - seeds.start) // 32
        partitioned[f"{group}_{scene}_{arm}_{index}"].extend(seq)
    (out / "traces").mkdir(exist_ok=True)
    for file, seq in partitioned.items():
        write(out / "traces" / (file + ".csv"), seq)
    affected = interruptions(data)
    if affected:
        if root:
            prior.retry(root, affected, folder, arms=ARMS, environments=designs, rollout=flight)
        groups = trials(folder.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        _, again, _ = analyze(groups, affected, out / "recheck", 1)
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

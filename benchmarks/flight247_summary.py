"""Audit R247 outcomes and compare whole seed clusters, including transfer."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight246_summary as old
from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_summary import trials
from benchmarks.flight239_summary import contrast
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_summary import read
from benchmarks.flight242_costs import cost_interval
from benchmarks.flight245 import cases as earlier
from benchmarks.flight246 import cases as previous
from benchmarks.flight247 import ARMS, COLUMNS, NAMP, SEEDS, STRESS, TRANSFER, cases, designs
from namp.protected import protection
from namp.timed_review import exposure

SCOPES = (("primary", SEEDS), ("stress", STRESS), ("transfer", TRANSFER))
REFS = ("R246", "R245", "pool", "CEM")
CORE = ("executed", "calls", "cpu", "over150ms")
EXTRA = (
    "path_requests",
    "path_hits",
    "saturated",
    "reviews",
    "conflicts",
    "leads",
    "distinct_gain",
    "displaced",
    "protected_wins",
    "chain_conflicts",
    "chain_wins",
)
METRICS = tuple(dict.fromkeys((*CORE, *old.FIELDS, *EXTRA)))


def guard(d, left, decay):
    a = d["guard"]
    scores, sources, roots = a["scores"], a["sources"], a["roots"]
    current = a["current"]
    assert current == a["original"][0] and len(roots) == len(sources) == len(scores)
    rows = d["timing"]["rows"]
    physical = [
        decay ** (left - s) * (0.8 + 0.2 * m) + 0.3 * g - exposure(g, m, s, left)
        for _, g, m, s in rows
    ]
    np.testing.assert_allclose(scores, physical, rtol=0, atol=1e-12)
    protected = protection(scores, sources, current)
    conflict = roots[current] != roots[protected]
    exact = sources[protected] in ("suffix", "chain")
    lead = conflict and scores[protected] >= scores[current] + (-0.03 if exact else 0.03)
    assert (a["protected"], a["conflict"], a["lead"]) == (protected, conflict, lead)
    order = [protected, current] if lead else [current, protected]
    order.extend(a["original"])
    order.extend(sorted(range(len(scores)), key=scores.__getitem__, reverse=True))
    unique = {}
    for i in order:
        unique.setdefault(tuple(roots[i]), i)
    ids = list(unique.values())[:3]
    assert len(ids) >= 2 and ids == a["indices"]
    w = d["wind"]
    assert ids == w["indices"] and w["roots"] == [roots[i] for i in ids]
    winner = ids[w["choice"]]
    won = conflict and winner == protected
    return dict(
        reviews=1,
        conflicts=int(conflict),
        leads=int(lead),
        distinct_gain=len(ids) - len({tuple(roots[i]) for i in a["original"]}),
        displaced=int(winner != current),
        protected_wins=int(won),
        chain_conflicts=int(conflict and exact),
        chain_wins=int(won and exact),
    )


def audit_episode(key, cls, arm, rows):
    scene, seed, task = key
    if arm not in NAMP:
        outcome, err = replay(cls, seed, task, arm, rows)
        width = {"CEM": 48, "CEM16": 32, "CEM8": 16, "pool": 17}[arm]
        for i, r in enumerate(rows):
            assert not r["audit"] and not r["full"]
            assert 0 < int(r["calls"]) <= width * (16 - i)
        return dict(
            scene=scene,
            seed=seed,
            task=task,
            arm=arm,
            outcome=outcome,
            cpu=round(sum(float(r["cpu"]) for r in rows), 8),
            error=round(err, 10),
            executed=sum(not r["cut"] for r in rows),
            calls=sum(int(r["calls"]) for r in rows),
            over150ms=sum(float(r["cpu"]) > 0.15 for r in rows),
        )
    result = old.audit_episode(key, cls, arm, rows, [], guarded=arm == "R247")
    totals = Counter()
    for r in rows:
        d = read(r)
        if r["cut"] or not int(r["full"]):
            assert not {"guard", "sharing", "saturation"}.intersection(d)
            continue
        n, h = d["sharing"]
        assert 0 <= h <= n and n - h == int(r["face_calls"])
        totals.update(path_requests=n, path_hits=h)
        if "guard" in d:
            assert arm == "R247"
            totals.update(guard(d, 17 - int(r["step"]), cls(seed, task).gamma))
        if "saturation" in d:
            level, delta, gain, stable, attempts = d["saturation"]
            assert arm == "R247" and level == int(r["iterations"]) and level >= 4
            assert 0 <= delta <= 0.025 and gain <= 0.05 and (stable or attempts)
            totals["saturated"] += 1
    result.update({k: totals[k] for k in EXTRA})
    return result


def first_full(key, seq, ref):
    for a, b in zip(seq[ref], seq["R247"]):
        if a["cut"] or b["cut"]:
            return
        assert a["full"] == b["full"]
        if int(a["full"]):
            for r in (a, b):
                d = read(r)
                yield dict(
                    scene=key[0],
                    seed=key[1],
                    task=key[2],
                    reference=ref,
                    arm=r["arm"],
                    step=r["step"],
                    changed=int(a["action"] != b["action"]),
                    calls=int(r["calls"]),
                    cpu=float(r["cpu"]),
                    face_calls=int(r["face_calls"]),
                    graph_ns=d["engine"][0],
                    retained=d["engine"][2],
                    fresh=d["engine"][3],
                    depth=int(r["coarse05"]),
                    span=d["span"],
                    coarse_goal=int(r["coarse_goal"]),
                )
            return
        assert a["action"] == b["action"]


def analyze(groups, keys, out, arms, refs):
    sims = dict(designs())
    assert set(groups) == {(*k, a) for k in keys for a in arms}
    episodes, pairs, first, details = [], [], [], []
    for key in keys:
        scene, seed, task = key
        cls = sims[scene]
        if scene.endswith("-1"):
            check_pair(cls, sims[scene[:-2] + "+1"], seed, task)
        if scene.startswith("gust"):
            quiet = sims["slot" + scene[-2:]](seed, task)
            strong = cls(seed, task)
            for attr in ("s", "goal", "centers"):
                np.testing.assert_array_equal(getattr(quiet, attr), getattr(strong, attr))
            np.testing.assert_array_equal(3 * quiet.wind, strong.wind)
        seq = {a: groups[(*key, a)] for a in arms}
        results = {a: audit_episode(key, cls, a, seq[a]) for a in arms}
        for result in results.values():
            episodes.append(
                {
                    k: result.get(k, "")
                    for k in ("scene", "seed", "task", "arm", "outcome", "error", *METRICS)
                }
            )
        for ref in refs:
            r = paired.compare(key, ref, "R247", seq, results)
            pairs.append(r)
            if ref not in NAMP:
                continue
            first.extend(first_full(key, seq, ref))
            if r["action_step"]:
                item = dict(r)
                for a in (ref, "R247"):
                    t = seq[a][r["action_step"] - 1]
                    d = read(t)
                    prefix = "old_" if a == ref else "new_"
                    for k in ("full", "coarse05", "coarse_goal", "measured_goal", "face_calls"):
                        item[prefix + k] = t[k]
                    item[prefix + "span"] = d.get("span", "")
                g = d.get("guard", {})
                item.update(
                    review=int(bool(g)),
                    conflict=int(g.get("conflict", False)),
                    lead=int(g.get("lead", False)),
                    saturation=int("saturation" in d),
                )
                details.append(item)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("episodes", episodes),
        ("pairs", pairs),
        ("first_full", first),
        ("divergences", details),
    ):
        if rows:
            write(out / (name + ".csv"), rows)
    return episodes, pairs, first


def sign_test(rows):
    """Two-sided exchange of the paired labels for all tasks of a seed together."""
    gains = Counter()
    for r in rows:
        gains[r["seed"]] += r["gain"]
    mass = Counter({0: 1})
    for delta in gains.values():
        updated = Counter()
        for value, n in mass.items():
            updated[value + delta] += n
            updated[value - delta] += n
        mass = updated
    observed = abs(sum(gains.values()))
    return sum(n for k, n in mass.items() if abs(k) >= observed) / sum(mass.values())


def differences(scope, rows):
    result = contrast(scope, [dict(r, checks=0, repicked=0, retargeted=0) for r in rows])
    return {
        k: v for k, v in result.items() if k not in ("checks", "repicked", "retargeted")
    } | dict(sign_p=sign_test(rows))


def ratios(scope, seeds, ref, rows, fields, *, target="R247"):
    totals = defaultdict(Counter)
    for r in rows:
        totals[r["seed"], r["arm"]].update({k: r[k] for k in fields})
    assert len(rows) % 2 == 0
    n = len(rows) // 2
    for name in fields:
        values = [[totals[s, a][name] for a in (ref, target)] for s in seeds]
        before, after = np.sum(values, axis=0) / n
        pct, lo, hi = cost_interval(values)
        yield dict(
            scope=scope,
            reference=ref,
            metric=name,
            pairs=n,
            before=round(float(before), 8),
            after=round(float(after), 8),
            pct=pct,
            lo=lo,
            hi=hi,
        )


def totals(scope, a, rows, *, metrics=METRICS):
    counts = Counter(r["outcome"] for r in rows)
    out = dict(
        scope=scope,
        arm=a,
        n=len(rows),
        seeds=len({r["seed"] for r in rows}),
        success=counts["success"],
        post=counts["post"],
        boundary=counts["boundary"],
        limit=counts["limit"],
        calls_cut=counts["calls"],
        cpu_cut=counts["cpu"],
        error=max(r["error"] for r in rows),
    )
    for k in metrics:
        out[k] = round(sum(r[k] for r in rows), 8) if rows[0].get(k, "") != "" else ""
    return out


def summarize(episodes, pairs, first, out, arms, refs, scopes):
    summary, contrasts, resources, matched, by_scene = [], [], [], [], []
    for name, seeds in scopes:
        items = [r for r in episodes if r["seed"] in seeds]
        for a in arms:
            records = [r for r in items if r["arm"] == a]
            summary.append(totals(name, a, records))
            for scene in sorted({r["scene"] for r in records}):
                by_scene.append(
                    dict(
                        scene=scene,
                        **totals(name, a, [r for r in records if r["scene"] == scene]),
                    )
                )
        for ref in refs:
            part = [r for r in pairs if r["seed"] in seeds and r["reference"] == ref]
            contrasts.append(differences(name, part))
            valid = {(r["scene"], r["seed"], r["task"]) for r in part if not r["cut"]}
            complete = [
                r
                for r in items
                if r["arm"] in (ref, "R247") and (r["scene"], r["seed"], r["task"]) in valid
            ]
            cols = (*CORE, "face_calls", "graph_ns", "full") if ref in NAMP else CORE
            if complete:
                resources.extend(ratios(name, seeds, ref, complete, cols))
            if ref in NAMP:
                init = [r for r in first if r["seed"] in seeds and r["reference"] == ref]
                if init:
                    matched.extend(
                        ratios(
                            name,
                            seeds,
                            ref,
                            init,
                            (
                                "calls",
                                "cpu",
                                "face_calls",
                                "graph_ns",
                                "depth",
                                "span",
                                "coarse_goal",
                                "changed",
                            ),
                        )
                    )
    for name, rows in (
        ("summary", summary),
        ("contrasts", contrasts),
        ("costs", resources),
        ("matched_costs", matched),
        ("by_scene", by_scene),
    ):
        if rows:
            write(out / (name + ".csv"), rows)


def retry(root, keys, folder, arms):
    from benchmarks.flight224 import restore
    from benchmarks.flight240 import run
    from benchmarks.flight247 import flight
    from experiments.hover181_warm import preload

    def design(parity):
        for scene, seed, task in keys:
            if (seed - 1) % 2 == parity:
                yield scene, dict(designs())[scene], seed, task, arms[::-1]

    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for parity in range(2):
        scheduled = list(design(parity))
        if scheduled:
            run(
                restore(root, 226101 + parity),
                folder,
                "retry" + str(parity),
                design=lambda _, batch=scheduled: batch,
                rollout=flight,
            )


def audit(data, out, folder, root=None):
    now = old.starts(cases)
    assert len(now) == 192 and now.isdisjoint(old.starts(previous) | old.starts(earlier))
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    assert len(keys) == len(set(keys)) == 576
    audit_set(data, out, folder, root, keys, ARMS, REFS, SCOPES, STRESS)


def audit_set(data, out, folder, root, keys, arms, refs, scopes, stress):
    episodes, pairs, first = analyze(data, keys, out, arms, refs)
    summarize(episodes, pairs, first, out, arms, refs, scopes)
    paired.save_traces(data, out, stress)
    affected = interruptions(data)
    if affected:
        if root:
            retry(root, affected, folder, arms)
        groups = trials(folder.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        _, again, _ = analyze(groups, affected, out / "recheck", arms, refs)
        clean = [r for r in pairs if (r["scene"], r["seed"], r["task"]) not in affected] + again
        write(
            out / "sensitivity.csv",
            [
                differences(
                    name, [r for r in clean if r["seed"] in seeds and r["reference"] == ref]
                )
                for name, seeds in scopes
                for ref in refs
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("output", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--recheck", type=Path)
    g.add_argument("--retry-root", type=Path)
    args = ap.parse_args()
    audit(
        trials(args.primary.glob("*.csv"), COLUMNS),
        args.output,
        args.recheck or args.output / "recheck",
        args.retry_root,
    )

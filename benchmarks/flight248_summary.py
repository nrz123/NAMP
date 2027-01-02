"""Reproduce the R248 paired experiment, offline route checks and budget accounting."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight242_summary as paired
from benchmarks import flight247_summary as old
from benchmarks import flight248_support as retained
from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_summary import read
from benchmarks.flight246_summary import starts
from benchmarks.flight247 import cases as previous
from benchmarks.flight247_confirm import cases as confirmation
from benchmarks.flight247_failures import describe
from benchmarks.flight248 import (
    ARMS,
    COLUMNS,
    NAMP,
    SCOPES,
    cases,
    designs,
    flight,
)
from experiments.flight203 import Limited

REFS = ("R247", "R246", "CEM8", "CEM")
FIELDS = (
    *old.METRICS,
    *retained.FIELDS,
    "exposed",
    "verified_steps",
    "missing_run",
    "unsupported_tail",
)
LABELS = ("scene", "seed", "task", "arm", "outcome", "error")


def episode(key, cls, arm, rows):
    # All R247 graph, timing, recovery and signed-wind contracts still apply.
    result = old.audit_episode(key, cls, "R247" if arm == "R248" else arm, rows)
    result["arm"] = arm
    if arm in NAMP:
        result.update(retained.support(key, cls, arm, rows))
        extra = describe(rows)
        result.update(
            exposed=int(extra["full"] > 0),
            verified_steps=extra["verified_steps"],
            missing_run=int(extra["first_two_misses"] > 0),
            unsupported_tail=extra["unsupported_tail"],
        )
    return {k: result.get(k, "") for k in (*LABELS, *FIELDS)}


def checked(item):
    key, seq = item
    scene, s, t = key
    envs = dict(designs())
    cls = envs[scene]
    if scene.endswith("-1"):
        check_pair(cls, envs[scene[:-2] + "+1"], s, t)
    if scene.startswith("gust") or scene in ("weave", "offset"):
        strong = cls(s, t)
        gust = scene.startswith("gust")
        quiet = envs["slot" + scene[-2:]](s, t) if gust else Limited(s, t)
        for k in ("s", "goal", "centers") if gust else ("s", "goal"):
            np.testing.assert_array_equal(getattr(quiet, k), getattr(strong, k))
        np.testing.assert_array_equal((3 if gust else 2) * quiet.wind, strong.wind)
    results = {a: episode(key, cls, a, seq[a]) for a in ARMS}
    pairs = [paired.compare(key, a, "R248", seq, results) for a in REFS]
    initial, first_roll = [], []
    for a, b in zip(seq["R247"], seq["R248"]):
        if a["cut"] or b["cut"]:
            break
        if "roll" in read(b):
            z = read(b)["roll"]
            assert initial
            first_roll.append(
                dict(
                    scene=scene,
                    seed=s,
                    task=t,
                    step=a["step"],
                    old_calls=a["calls"],
                    new_calls=b["calls"],
                    old_cpu=a["cpu"],
                    new_cpu=b["cpu"],
                    old_full=a["full"],
                    new_full=b["full"],
                    accepted=int(z["chosen"] >= 0),
                    changed=int(a["action"] != b["action"]),
                    gain=pairs[0]["gain"],
                )
            )
            break
        # The discovery decision and all preceding controls must coincide.
        paired.same_history(a, b, ("arm",))
        if a["full"] == "1" and not initial:
            initial.append(
                dict(
                    scene=scene,
                    seed=s,
                    task=t,
                    step=a["step"],
                    action=a["action"],
                    calls=a["calls"],
                    span=read(a)["span"],
                    depth=a["coarse05"],
                )
            )
    if results["R248"]["rolls"] and not pairs[0]["cut"]:
        assert first_roll
    divergences = []
    for pair in pairs[:2]:
        if not pair["action_step"]:
            continue
        i = pair["action_step"] - 1
        a, b = seq[pair["reference"]][i], seq["R248"][i]
        z = read(b).get("roll", {})
        j = z.get("chosen", -1)
        divergences.append(
            dict(
                pair,
                old_full=a["full"],
                new_full=b["full"],
                rolled=int(bool(z)),
                accepted=int(j >= 0),
                held=z.get("held", ""),
                source=z["sources"][j] if j >= 0 else "",
                bias=z.get("bias", ""),
                gap=z["rows"][j][2] if j >= 0 else "",
                stress=z.get("stress", ""),
            )
        )
    return list(results.values()), pairs, initial, divergences, first_roll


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
    for j, name in enumerate(("episodes", "pairs", "discovery", "divergences", "first_roll")):
        rows = [r for part in parts for r in part[j]]
        records.append(rows)
        if rows:
            write(out / (name + ".csv"), rows)
    return records[:2]


def reach_interval(group, seeds, ref, records, metric, *, target="R248"):
    totals = defaultdict(Counter)
    for r in records:
        totals[r["seed"], r["arm"]].update({k: r[k] for k in (metric, "carry_slots")})
    data = np.array(
        [
            [[totals[s, a][k] for k in (metric, "carry_slots")] for a in (ref, target)]
            for s in seeds
        ]
    )
    draws = np.random.default_rng(248).multinomial(
        len(seeds), np.full(len(seeds), 1 / len(seeds)), 20000
    )
    samples = (draws @ data.reshape(len(seeds), 4)).reshape(-1, 2, 2)
    samples = samples[(samples[:, :, 1] > 0).all(axis=1)]
    rates = 100 * samples[:, :, 0] / samples[:, :, 1]
    lo, hi = np.quantile(rates[:, 1] - rates[:, 0], [0.025, 0.975])
    z = data.sum(axis=0)
    before, after = 100 * z[:, 0] / z[:, 1]
    return dict(
        scope=group,
        reference=ref,
        metric=metric,
        before=round(before, 5),
        after=round(after, 5),
        pp=round(after - before, 5),
        lo=round(lo, 5),
        hi=round(hi, 5),
    )


def summarize(
    out,
    episodes,
    pairs,
    data,
    *,
    scopes=SCOPES,
    arms=ARMS,
    refs=REFS,
    target="R248",
    namp=NAMP,
    fields=FIELDS,
):
    tables = defaultdict(list)
    for name, seeds in scopes:
        items = [r for r in episodes if r["seed"] in seeds]
        for arm in arms:
            records = [r for r in items if r["arm"] == arm]
            timings = [
                1000 * float(row["cpu"])
                for k, seq in data.items()
                if k[1] in seeds and k[3] == arm
                for row in seq
            ]
            total = old.totals(name, arm, records, metrics=fields)
            tables["summary"].append(
                dict(
                    total,
                    p50_ms=round(np.median(timings), 5),
                    p95_ms=round(np.quantile(timings, 0.95), 5),
                )
            )
            for scene in sorted({r["scene"] for r in records}):
                subset = [r for r in records if r["scene"] == scene]
                tables["by_scene"].append(
                    dict(scene=scene, **old.totals(name, arm, subset, metrics=fields))
                )
        for ref in refs:
            part = [r for r in pairs if r["seed"] in seeds and r["reference"] == ref]
            tables["contrasts"].append(old.differences(name, part))
            valid = {(r["scene"], r["seed"], r["task"]) for r in part if not r["cut"]}
            clean = [
                r
                for r in items
                if r["arm"] in (ref, target) and (r["scene"], r["seed"], r["task"]) in valid
            ]
            cols = (*old.CORE, "face_calls", "graph_ns", "full") if ref in namp else old.CORE
            tables["costs"].extend(old.ratios(name, seeds, ref, clean, cols, target=target))
            if ref in namp:
                for metric in ("carried", "still_reaches", "still_clear"):
                    tables["retention"].append(
                        reach_interval(name, seeds, ref, clean, metric, target=target)
                    )
    for k, rows in tables.items():
        write(out / (k + ".csv"), rows)


def retry(root, affected, folder, *, arms=ARMS, environments=designs, rollout=flight):
    from benchmarks.flight224 import restore
    from benchmarks.flight240 import run
    from experiments.hover181_warm import preload

    preload()
    folder.mkdir(exist_ok=True, parents=True)
    for i in range(2):
        batch = [
            (scene, dict(environments())[scene], s, t, arms[::-1])
            for scene, s, t in affected
            if (s - 1) % 2 == i
        ]
        if batch:
            run(
                restore(root, 226101 + i),
                folder,
                "retry" + str(i),
                design=lambda _, batch=batch: batch,
                rollout=rollout,
            )


def audit(data, out, workers, folder, root):
    now = starts(cases)
    assert len(now) == 256 and now.isdisjoint(starts(previous) | starts(confirmation))
    keys = sorted((name, s, t) for i in range(8) for name, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 640
    episodes, pairs = analyze(data, keys, out, workers)
    summarize(out, episodes, pairs, data)
    partitioned = defaultdict(list)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        group, seeds = next((k, x) for k, x in SCOPES if seed in x)
        # Keep each raw trace file small. A trajectory never crosses files.
        index = (seed - seeds.start) // 32
        partitioned[f"{group}_{scene}_{arm}_{index}"].extend(seq)
    (out / "traces").mkdir(exist_ok=True)
    for file, seq in partitioned.items():
        write(out / "traces" / (file + ".csv"), seq)
    affected = interruptions(data)
    if affected:
        if root:
            retry(root, affected, folder)
        groups = trials(folder.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(data[k], seq):
                if a["cut"] or b["cut"]:
                    break
                paired.same_history(a, b)
        _, again = analyze(groups, affected, out / "recheck", 1)
        clean = [r for r in pairs if (r["scene"], r["seed"], r["task"]) not in affected] + again
        write(
            out / "sensitivity.csv",
            [
                old.differences(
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

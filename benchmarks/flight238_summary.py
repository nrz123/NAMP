"""Replay R238, validate matched action sets, and separate cuts from decisions."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks import flight238 as main
from benchmarks import flight238_forks as fork
from benchmarks import flight238_holdout as fresh
from benchmarks.flight234_summary import write
from benchmarks.flight236_summary import verify
from benchmarks.flight237 import TASKS, designs
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_recheck import cases as cut_cases
from experiments.flight238 import ARMS

CLOCK = ("cpu", *main.TIMES)


def trials(paths, columns):
    groups = defaultdict(list)
    for path in paths:
        with path.open(newline="") as fp:
            reader = csv.DictReader(fp)
            assert reader.fieldnames == columns
            for r in reader:
                groups[r["scene"], int(r["seed"]), r["task"], r["arm"]].append(r)
    for seq in groups.values():
        seq.sort(key=lambda r: int(r["step"]))
    return groups


def command(u):
    return " ".join(str(float(x)) for x in u)


def comparison(row):
    if not row.get("comparison"):
        return None
    c = json.loads(row["comparison"])
    roots = c["roots"]
    assert len(roots) == len(c["full_q"]) == len(c["local_q"])
    assert len(row["fingerprint"]) == 64
    for side in ("full", "local"):
        assert 0 <= c[side + "_rank"] < len(roots) and 0 <= c[side + "_index"] < len(roots)
        if c["trials"]:
            assert c["trials"][c[side + "_trial"]][0] == c[side + "_index"]
    side = "local" if row["arm"] == "local" else "full"
    assert command(roots[c[side + "_index"]]) == row["action"]
    return c


def actions(key, row, c):
    scene, seed, task = key
    local, full = c["local_rank"], c["full_rank"]
    x, y = c["local_index"], c["full_index"]
    roots = c["roots"]
    options = {t[0] for t in c["trials"]}
    delta = max(abs(a - b) for a, b in zip(c["full_q"], c["local_q"], strict=True))
    return dict(
        scene=scene,
        seed=seed,
        task=task,
        step=int(row["step"]),
        candidates=len(roots),
        reviewed=len(c["trials"]),
        max_shift=delta,
        changed_q=int(delta > 1e-10),
        rank_change=int(roots[local] != roots[full]),
        route_change=int(c["local_trial"] != c["full_trial"]),
        action_change=int(roots[x] != roots[y]),
        both_reviewed=int(local in options and full in options),
        either_reviewed=int(local in options or full in options),
        local_winner=command(roots[local]),
        full_winner=command(roots[full]),
        local_at_local=c["local_q"][local],
        local_at_full=c["local_q"][full],
        full_at_local=c["full_q"][local],
        full_at_full=c["full_q"][full],
        local_action=command(roots[x]),
        full_action=command(roots[y]),
        hit=row["witness_decisions"],
        repair=row["repair_selected"],
        fingerprint=row["fingerprint"],
    )


def episode(key, cls, arm, rows):
    scene, seed, task = key
    # All arms use the G ledger and the same obstacle/terminal semantics.
    result, error = verify(scene, cls, seed, task, "R236-G", rows)
    done = [r for r in rows if not r["cut"]]
    if arm in ARMS:
        for r in rows:
            assert all(int(r[k]) >= 0 for k in main.TIMES)
            assert (
                bool(r["comparison"])
                == bool(r["fingerprint"])
                == (r["full"] == "1" and not r["cut"])
            )
            comparison(r)
    counts = {
        k: sum(int(r[k] or 0) for r in done)
        for k in ("full", "coarse_graphs", "fine_goal", "coarse_goal", "repair_selected")
    }
    return dict(
        scene=scene,
        seed=seed,
        task=task,
        arm=arm,
        outcome=result,
        executed=len(done),
        calls=sum(int(r["calls"]) for r in rows),
        cpu=round(sum(float(r["cpu"]) for r in rows), 6),
        **{k: sum(int(r.get(k, 0)) for r in rows) for k in main.TIMES},
        over150ms=sum(float(r["cpu"]) > 0.15 for r in rows),
        height_fail=int(result == "boundary" and abs(float(rows[-1]["height"])) >= 1),
        error=round(error, 10),
        **counts,
    )


def paired(key, seq, episodes, a, b):
    # Compare every action at a common state, including the first divergence.
    change = route = checks = 0
    for i, (left, right) in enumerate(zip(seq[a], seq[b]), 1):
        if left["cut"] or right["cut"]:
            break
        if a == "local":
            assert (
                left["fingerprint"] == right["fingerprint"]
                and left["comparison"] == right["comparison"]
            )
            assert left["calls"] == right["calls"]
            c = comparison(right)
            if c:
                checks += 1
                route = int(c["local_trial"] != c["full_trial"]) * i
        elif a != "raw_local":
            assert all(left[k] == right[k] for k in left if k not in (*CLOCK, "arm")), (key, i)
        if left["action"] != right["action"]:
            change = i
        if change or route:
            break
    x, y = episodes[a]["outcome"], episodes[b]["outcome"]
    cut = x in ("cpu", "calls") or y in ("cpu", "calls")
    gain = int(y == "success") - int(x == "success")
    if not cut and not change and not route:
        assert x == y and len(seq[a]) == len(seq[b])
    return dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        reference=a,
        comparison=b,
        before=x,
        after=y,
        cut=int(cut),
        first_action=change,
        first_route=route,
        matched_reviews=checks,
        gain=gain,
    )


def overall(scope, arm, rows):
    counts = Counter(r["outcome"] for r in rows)
    costs = (
        "executed",
        "calls",
        "over150ms",
        "height_fail",
        "full",
        "coarse_graphs",
        "fine_goal",
        "coarse_goal",
        "repair_selected",
    )
    return dict(
        scope=scope,
        arm=arm,
        n=len(rows),
        **{k: counts[k] for k in ("success", "post", "boundary", "limit")},
        cpu_cut=counts["cpu"],
        calls_cut=counts["calls"],
        cpu_seconds=round(sum(r["cpu"] for r in rows), 6),
        **{
            k[:-3] + "_seconds": round(sum(r[k] for r in rows) * 1e-9, 6) if arm in ARMS else ""
            for k in main.TIMES
        },
        **{k: sum(r[k] for r in rows) for k in costs},
        max_error=max((r["error"] for r in rows), default=0),
    )


def scopes(items):
    yield "all", items
    for name in ("standard", "bank", "window", "slot", "gust"):
        part = [
            r
            for r in items
            if (
                r["scene"][:-2] == name
                or name == "standard"
                and not r["scene"].startswith("gust")
            )
        ]
        if part and len(part) < len(items):
            yield name, part


def summarize(output, arms, episodes, pairs):
    write(output / "episodes.csv", episodes)
    write(output / "pairs.csv", pairs)
    summary = []
    for scope, rows in scopes(episodes):
        summary.extend(
            overall(scope, arm, [r for r in rows if r["arm"] == arm]) for arm in arms
        )
    contrasts = []
    for ref, alt in dict.fromkeys((p["reference"], p["comparison"]) for p in pairs):
        group = [r for r in pairs if r["reference"] == ref and r["comparison"] == alt]
        for scope, rows in scopes(group):
            valid = [r for r in rows if not r["cut"]]
            keys = {(r["scene"], r["seed"], r["task"]) for r in valid}
            costs = []
            for arm in (ref, alt):
                subset = [
                    e
                    for e in episodes
                    if e["arm"] == arm and (e["scene"], e["seed"], e["task"]) in keys
                ]
                costs.append(overall(scope, arm, subset))
            contrasts.append(
                dict(
                    scope=scope,
                    reference=ref,
                    comparison=alt,
                    n=len(rows),
                    matched=len(valid),
                    cut_pairs=len(rows) - len(valid),
                    wins_including_cuts=sum(r["gain"] == 1 for r in rows),
                    losses_including_cuts=sum(r["gain"] == -1 for r in rows),
                    both=sum(r["before"] == r["after"] == "success" for r in valid),
                    gained=sum(r["gain"] == 1 for r in valid),
                    lost=sum(r["gain"] == -1 for r in valid),
                    neither=sum(
                        r["before"] != "success" and r["after"] != "success" for r in valid
                    ),
                    changed=sum(r["first_action"] > 0 for r in valid),
                    reviews=sum(r["matched_reviews"] for r in valid),
                    **{
                        prefix + "_" + k: c[k]
                        for prefix, c in zip(("ref", "alt"), costs, strict=True)
                        for k in ("calls", "cpu_seconds", "build_seconds", "backup_seconds")
                    },
                )
            )
    write(output / "summary.csv", summary)
    write(output / "contrasts.csv", contrasts)


def decisions(output, rows, pairs):
    # Same-start prefixes only. No credit for a potentially different state
    # after changing the selected route. Exclude both sides of any CPU cut.
    index = {(r["scene"], r["seed"], r["task"]): r for r in pairs if r["reference"] == "local"}
    matched = []
    for r in rows:
        key = r["scene"], r["seed"], r["task"]
        pair = index[key]
        pivot = pair["first_action"] or pair["first_route"]
        if not pair["cut"] and (not pivot or r["step"] <= pivot):
            matched.append(r)
    assert len(matched) == sum(p["matched_reviews"] for p in index.values() if not p["cut"])
    report = []
    for scope, group in scopes(matched):
        shifts = [r for r in group if r["rank_change"]]
        report.append(
            dict(
                scope=scope,
                decisions=len(group),
                score_changed=sum(r["changed_q"] for r in group),
                winner_changed=len(shifts),
                unique_flights=len({(r["scene"], r["seed"], r["task"]) for r in shifts}),
                neither_in_review=sum(not r["either_reviewed"] for r in shifts),
                both_in_review=sum(r["both_reviewed"] for r in shifts),
                hit_when_shifted=sum(int(r["hit"]) for r in shifts),
                repair_when_shifted=sum(int(r["repair"]) for r in shifts),
                action_when_shifted=sum(r["action_change"] for r in shifts),
                action_changed=sum(r["action_change"] for r in group),
            )
        )
    write(output / "mechanism.csv", report)


def timing(output, episodes, pairs):
    # Only use complete periods with equivalent work. Resample whole seeds,
    # including the tasks and mirrored layouts sharing that seed's wind tape.
    arms = sorted({e["arm"] for e in episodes})
    if "R238" in arms:
        ref, alt = "R236-G", "R238"
        metrics = ("cpu",)
    elif "original" in arms:
        ref, alt = "original", "optimized"
        metrics = ("cpu", "build_ns", "backup_ns")
    else:
        return
    valid = {
        (r["scene"], r["seed"], r["task"])
        for r in pairs
        if r["reference"] == ref and not r["cut"]
    }
    seeds = sorted({s for _, s, _ in valid})
    if not seeds:
        return
    rng = np.random.default_rng(238)
    resample = rng.integers(len(seeds), size=(10000, len(seeds)))
    summary = []
    for metric in metrics:
        grouped = Counter()
        for e in episodes:
            if (e["scene"], e["seed"], e["task"]) in valid:
                grouped[e["seed"], e["arm"]] += e[metric]
        costs = np.array([[grouped[s, ref], grouped[s, alt]] for s in seeds], dtype=float)
        if not costs[:, 0].sum():
            continue
        sampled = costs[resample].sum(axis=1)
        sampled = sampled[sampled[:, 0] > 0]
        lo, hi = np.percentile(100 * (1 - sampled[:, 1] / sampled[:, 0]), [2.5, 97.5])
        summary.append(
            dict(
                metric=metric,
                seeds=len(seeds),
                pairs=len(valid),
                lower_cost_seeds=int((costs[:, 0] > costs[:, 1]).sum()),
                saving_pct=round(100 * (1 - costs[:, 1].sum() / costs[:, 0].sum()), 4),
                low_pct=round(float(lo), 4),
                high_pct=round(float(hi), 4),
            )
        )
    if summary:
        write(output / "timing.csv", summary)


def audit(paths, output, mode, primary=None):
    spec = {"matched": main, "holdout": fresh, "fork": fork, "recheck": main}[mode]
    arms = spec.ARMS
    data = trials(paths, spec.COLUMNS)
    episodes, pairs, details = [], [], []
    logs = defaultdict(list)
    targets = {}
    if mode == "fork":
        for scene, _, seed, task, prefix, c in fork.cases(
            sorted((primary / "traces").glob("*.csv"))
        ):
            targets[scene, seed, task] = (prefix, c)
    if mode == "recheck":
        targets = dict.fromkeys(cut_cases(primary))
    scenes = dict(main.courses() if spec is main else designs())
    for scene, cls in scenes.items():
        for seed in fresh.SEEDS if mode == "holdout" else main.SEEDS:
            for task in TASKS:
                key = scene, seed, task
                if mode in ("fork", "recheck") and key not in targets:
                    continue
                if scene.endswith("-1"):
                    check_pair(cls, scenes[scene[:-2] + "+1"], seed, task)
                if scene.startswith("gust"):
                    w = cls(seed, task)
                    other = scenes["slot" + scene[-2:]](seed, task)
                    for name in ("s", "goal", "centers"):
                        np.testing.assert_array_equal(getattr(w, name), getattr(other, name))
                    np.testing.assert_array_equal(w.wind, other.wind * 3)
                seq, group = {}, {}
                for arm in arms:
                    rows = seq[arm] = data.pop((*key, arm))
                    group[arm] = episode(key, cls, arm, rows)
                    episodes.append(group[arm])
                    logs[scene].extend(rows)
                    if mode == "fork":
                        prefix, c = targets[key]
                        for i, r in enumerate(rows):
                            assert int(r["pivot"]) == len(prefix) + 1
                            if not r["cut"] and i <= len(prefix):
                                expected = (
                                    prefix[i]["action"]
                                    if i < len(prefix)
                                    else command(c["roots"][c[arm[4:] + "_rank"]])
                                )
                                assert r["action"] == expected
                    if arm == "optimized":
                        for row in rows:
                            c = comparison(row)
                            if c:
                                details.append(actions(key, row, c))
                for a, b in (
                    [("original", "optimized"), ("local", "optimized")]
                    if spec is main
                    else [tuple(arms) if mode == "holdout" else tuple(reversed(arms))]
                ):
                    pairs.append(paired(key, seq, group, a, b))
    assert not data
    (output / "traces").mkdir(exist_ok=True, parents=True)
    for scene, rows in logs.items():
        write(output / "traces" / (scene + ".csv"), rows)
    summarize(output, arms, episodes, pairs)
    if mode != "recheck":
        timing(output, episodes, pairs)
    if details:
        write(output / "decisions.csv", details)
        decisions(output, details, pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument(
        "--mode", choices=("matched", "holdout", "fork", "recheck"), default="matched"
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--primary", type=Path)
    args = ap.parse_args()
    if args.mode in ("fork", "recheck") and args.primary is None:
        ap.error("this mode requires --primary")
    audit(args.paths, args.output, args.mode, args.primary)

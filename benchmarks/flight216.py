"""Audit R216 without any updates to the trained policy or queries inside the planner."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks import flight_archive
from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import diagnose
from benchmarks.flight212 import channels, cutoffs
from benchmarks.flight213 import geometry
from benchmarks.flight214 import audit_actions
from experiments.flight209 import GROUPS
from experiments.flight216 import ARMS, POLICIES, ROOT, TEST, config, study
from experiments.flight216_run import PROBE, controls, mode
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from scenarios.flight203 import TASKS, Flight

METRICS = (
    "success",
    "strict",
    "z_exit",
    "xy_exit",
    "timeout",
    "cutoff",
    "first_hit",
    "first_coarse_only",
    "first_scale",
    "reached",
    "coarse_ever",
    "first_material",
)


def training(root):
    banks = flight_archive.training(root, study, digests=True, allow_idle=True)
    stats = []
    for arm in ARMS:
        assert config(arm) == config("greedy")
        for group in GROUPS:
            path = root / arm / group / "training.json.gz"
            logs = read(path)["episodes"]
            attempts = [item for e in logs for item in e["restarts"]]
            stats.append(
                dict(
                    arm=arm,
                    group=group,
                    episodes=len(logs),
                    prior_calls=sum(e["metrics"]["prior_calls"] for e in logs),
                    pairs=sum(len(e["window"]["pairs"]) for e in logs),
                    updates=sum(len(e["window"]["updates"]) for e in logs),
                    cpu_restarts=sum(x == "cpu" for x, _ in attempts),
                    clock_restarts=sum(x == "clock" for x, _ in attempts),
                )
            )
    save_table(root / "learning.csv", stats)
    return banks


def verify_policy(arm, s):
    geometry(s, "centered")
    channels(s, "scalar")
    audit_actions(s, "r214")
    assert len(s["policy"]) == len(s["contacts"])
    for k, row in enumerate(s["policy"]):
        assert row["free"] == (k < 3)
        assert row["error"] <= 1e-9 and 0 < row["nodes"] <= config(arm).budget_cap
        w = np.array(row["weights"])
        assert len(w) == len(controls(row)) and np.all(w >= 0) and np.isfinite(w).all()
        live = row["live"]
        assert abs(sum(w) - bool(live)) < 1e-10
        assert all(w[j] == 0 for j in range(len(w)) if j not in live)
        if not live:
            continue
        if not row["free"]:
            assert max(w) == 1 and list(mode(row)) == s["requests"][k - 3][1]
            continue
        # Independently reproduce normalization and stable index tie-breaking.
        scores = np.asarray(row["scores"])
        best = sorted(live, key=lambda j: -scores[j])
        policy = POLICIES[arm]
        target = np.zeros_like(w)
        if policy is None:
            target[best[0]] = 1
        else:
            ids = best[: policy.top_k]
            temperature = policy.temperature * policy.decay**k
            exp = np.exp((scores[ids] - scores[ids[0]]) / temperature)
            target[ids] = exp / sum(exp)
        assert np.allclose(target, w, atol=1e-12, rtol=0)


def inspect(data, banks):
    c, t, arm = data["seed"], data["task"], data["arm"]
    r = summary("trials", c, t, arm, data, banks)
    assert r["over_steps"] == r["repeat_increments"] == 0
    diagnose(data)  # MuJoCo replay of every logged state, same wind and event.
    log = data["log"]
    for s in log:
        verify_policy(arm, s)
    first = log[0]

    def peak(s):
        return max(v[0] for levels in s["contacts"] for v in levels)

    def scaled(s):
        return any(s["paths"])

    def depth(s):
        return max(layer[0][2] for layer in s["contacts"][:3])

    r.update(
        timeout=int(not data["event"]),
        first_hit=int(peak(first) > 0),
        first_mass=peak(first),
        first_material=int(peak(first) >= 0.01),
        first_scale=int(scaled(first)),
        first_depth=depth(first),
        first_nodes=first["policy"][0]["nodes"],
        full_first=int(first["policy"][0]["nodes"] == config(arm).budget_cap),
        first_depth1=first["contacts"][0][0][2],
        first_span=max(first["geometry"][0][0][3]),
        root_positive_steps=sum(any(v[0] > 1e-10 for v in s["parts"]) for s in log),
        coarse_exec_steps=sum(s["parts"][-1][3] > 1e-10 for s in log),
        coarse_ever=int(any(map(scaled, log))),
        scaled_steps=sum(map(scaled, log)),
        contact_steps=sum(peak(s) > 0 for s in log),
        hit01_steps=sum(peak(s) >= 0.01 for s in log),
        strong_steps=sum(peak(s) >= 0.5 for s in log),
        fine_depth_total=sum(map(depth, log)),
        first_three=sum(v["free"] for s in log for v in s["policy"]),
        extra=sum(len(s["requests"]) for s in log),
    )
    return r


def suffix_labels(e, log, i, actions):
    """Replace one control, replay the logged suffix to its original endpoint.

    These are successes witnessed by one fixed suffix only. Never used by a planner.
    """
    state = log[i - 1]["state"] if i else e.s
    pos = np.repeat([state], len(actions), axis=0)
    events = np.zeros(len(actions), dtype=int)
    for k in range(i, len(log)):
        active = np.flatnonzero(events == 0)
        if not len(active):
            break
        a = (
            np.array(actions)[active]
            if k == i
            else np.repeat([log[k]["action"]], len(active), axis=0)
        )
        y = e.predict_many(pos[active], a)
        y[:, 6:9] += e.wind[k]
        pos[active] = y
        events[active] = [e.event(x) for x in y]
    return dict(zip(actions, events.tolist(), strict=True))


def decisions(data):
    log = data["log"]
    e = Flight(data["seed"], data["task"])
    for i, s in enumerate(log):
        policy = s["policy"][:3]
        if not all(r["live"] for r in policy):
            continue
        original = tuple(s["action"])
        by_round = [
            dict(zip(map(tuple, controls(r)), r["weights"], strict=True)) for r in policy
        ]
        eligible = {tuple(controls(r)[k]) for r in policy for k in r["live"]}
        before = e.calls
        outcomes = suffix_labels(e, log, i, sorted(eligible | {original}))
        assert outcomes[original] == data["event"]
        good = {a for a in eligible if outcomes[a] == 1}
        modes = list(map(mode, policy))
        peaks = [max(w.values()) for w in by_round]
        # Count ties before any top-K filter or deterministic tie breaking.
        scores = [[r["scores"][j] for j in r["live"]] for r in policy]
        ties = [x.count(max(x)) for x in scores]
        yield dict(
            seed=data["seed"],
            task=data["task"],
            arm=data["arm"],
            step=i + 1,
            choices=len(eligible),
            good=len(good),
            informative=int(0 < len(good) < len(eligible)),
            max1=peaks[0],
            max2=peaks[1],
            max3=peaks[2],
            **{f"tied{k}": int(n > 1) for k, n in enumerate(ties, 1)},
            tied_count3=ties[2],
            concentrated=int(peaks[2] >= 0.95),
            stable=int(modes[1] == modes[2]),
            changed=int(modes[0] != modes[2]),
            monotone=int(peaks[0] <= peaks[1] + 1e-12 and peaks[1] <= peaks[2] + 1e-12),
            final_match=int(modes[2] == original),
            suffix_calls=e.calls - before,
            **{
                f"good_mass{k}": sum(w[a] for a in good if a in w)
                for k, w in enumerate(by_round, 1)
            },
            **{f"good_top{k}": int(a in good) for k, a in enumerate(modes, 1)},
        )


def verify_probe(data, p):
    c, t, a = data["seed"], data["task"], data["arm"]
    assert (p["seed"], p["task"], p["arm"], p["checkpoint"]) == (c, t, a, data["checkpoint"])
    first = data["log"][0]
    actions = [mode(first["policy"][k]) for k in (0, 2)]
    events = []
    calls = plans = 0
    for i, action in enumerate(actions):
        if action is None:
            assert str(i) not in p["results"]
            return None
        r = p["results"][str(i)]
        if r["source"] == "main":
            assert tuple(first["action"]) == action and data["event"] == r["event"]
        elif r["source"] == "same":
            assert i == 1 and actions[0] == action and events[0] == r["event"]
        else:
            assert r["source"] == "rerun" and tuple(r["log"][0][0]) == action
            e = Flight(c, t)
            for u, y, n, cpu in r["log"]:
                assert (
                    not e.event(e.s) and e.steps < e.limit and 0 < cpu <= LIMIT and 0 < n <= CAP
                )
                assert np.allclose(e.step(u), y, atol=1e-10, rtol=0)
                calls += n
                plans += 1
            assert e.event(e.s) == r["event"] and (r["event"] or e.steps == e.limit)
        events.append(r["event"])
    return dict(
        seed=c,
        task=t,
        arm=a,
        changed=int(actions[0] != actions[1]),
        success1=int(events[0] == 1),
        success3=int(events[1] == 1),
        fail1=int(events[0] == -1),
        fail3=int(events[1] == -1),
        calls=calls,
        plans=plans,
    )


def summarize(rows):
    for group, task in [
        ("all", "all"),
        *((g, "all") for g in GROUPS),
        *(("all", t) for t in TASKS),
    ]:
        for arm in ARMS:
            samples = [
                r
                for r in rows
                if r["arm"] == arm
                and group in ("all", r["group"])
                and task in ("all", r["task"])
            ]

            def total(k):
                return sum(r[k] for r in samples)

            yield dict(
                group=group,
                task=task,
                arm=arm,
                n=len(samples),
                **{
                    k: total(k)
                    for k in (
                        *METRICS,
                        "steps",
                        "choices",
                        "scaled_steps",
                        "contact_steps",
                        "hit01_steps",
                        "full_first",
                        "root_positive_steps",
                        "coarse_exec_steps",
                        "strong_steps",
                        "extra",
                        "calls",
                        "cpu",
                    )
                },
                first_mass=total("first_mass") / len(samples),
                first_depth1=total("first_depth1") / len(samples),
                first_depth=total("first_depth") / len(samples),
                avg_depth=total("fine_depth_total") / total("steps"),
                avg_calls=total("calls") / total("steps"),
                avg_cpu=total("cpu") / total("steps"),
                max_calls=max(r["max_calls"] for r in samples),
                max_cpu=max(r["max_cpu"] for r in samples),
            )


def comparisons(rows, seeds):
    """Keep the seven tasks together. Resample paired seeds within each training stream."""
    rng = np.random.default_rng(216)
    n = len(seeds)
    weights = np.zeros((20000, n))
    for group in GROUPS:
        idx = [i for i, c in enumerate(seeds) if stream(c) == group]
        weights[:, idx] = rng.multinomial(len(idx), [1 / len(idx)] * len(idx), len(weights))
    cases = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    keys = [(s, t) for s in seeds for t in TASKS]
    assert len(cases) == len(rows) == len(keys) * 4
    for arm in ARMS[1:]:
        pairs = [(cases[s, t, "greedy"], cases[s, t, arm]) for s, t in keys]
        for cohort in ("all", "first_complete"):
            mask = np.asarray(
                [cohort == "all" or not (x["cutoff"] or y["cutoff"]) for x, y in pairs]
            )
            den = weights @ mask.reshape(n, -1).sum(axis=1)
            assert np.all(den > 0)
            for k in METRICS if cohort == "all" else ("success", "z_exit", "reached"):
                x, y = np.array([(a[k], b[k]) for a, b in pairs]).T
                delta = (y - x) * mask
                draws = weights @ delta.reshape(n, -1).sum(axis=1) / den
                lo, hi = np.quantile(draws, [0.025, 0.975])
                yield dict(
                    arm=arm,
                    cohort=cohort,
                    metric=k,
                    n=mask.sum(),
                    greedy=x[mask].sum(),
                    treatment=y[mask].sum(),
                    added=(delta > 0).sum(),
                    removed=(delta < 0).sum(),
                    change=delta.sum() / mask.sum(),
                    low=lo,
                    high=hi,
                )


def concentration(rows):
    for arm in ARMS:
        for label in ("all", "first", "informative"):
            sample = [
                r
                for r in rows
                if r["arm"] == arm
                and (
                    label == "all"
                    or (label == "first" and r["step"] == 1)
                    or (label == "informative" and r["informative"])
                )
            ]
            keys = (
                "max1",
                "max2",
                "max3",
                "tied1",
                "tied2",
                "tied3",
                "tied_count3",
                "concentrated",
                "stable",
                "changed",
                "monotone",
                "final_match",
                "good_mass1",
                "good_mass2",
                "good_mass3",
                "good_top1",
                "good_top2",
                "good_top3",
            )
            yield dict(
                arm=arm,
                subset=label,
                n=len(sample),
                **{k: np.mean([r[k] for r in sample]) if sample else "" for k in keys},
            )


def probe_summary(rows):
    for arm in ARMS:
        rs = [x for x in rows if x["arm"] == arm]
        yield dict(
            arm=arm,
            n=len(rs),
            **{
                k: sum(r[k] for r in rs)
                for k in ("changed", "success1", "success3", "fail1", "fail3", "plans", "calls")
            },
            gained=sum(r["success3"] > r["success1"] for r in rs),
            lost=sum(r["success3"] < r["success1"] for r in rs),
        )


def load_banks(root):
    # For evaluating archived trajectories after the separate training audit.
    with (root / "training.csv").open() as fp:
        return {
            ("trials", r["arm"], r["group"]): r["output_digest"] for r in csv.DictReader(fp)
        }


def collect(root, kind, arm, group, seeds):
    docs = flight_archive.pack(root, kind, group, arm, test=seeds)
    expected = [(s, t) for s in seeds if stream(s) == group for t in TASKS]
    assert [(d["seed"], d["task"]) for d in docs] == expected
    for d in docs:
        assert d["arm"] == arm
    return docs


def probe_cutoffs(root):
    extras = []
    for f in sorted((root / "probes").glob("*/*.cutoff")):
        seed, task = f.stem.split("_")
        for attempt, step in enumerate(f.read_text().splitlines(), 1):
            extras.append(
                dict(arm=f.parent.name, seed=seed, task=task, attempt=attempt, step=step)
            )
    if extras:
        save_table(root / "probe_timeouts.csv", extras)


def time_limits(folder, rows):
    lost = cutoffs(folder)
    for r in rows:
        r["cutoff"] = int((r["arm"], r["seed"], r["task"]) in lost)
        r["strict"] = r["success"] * (1 - r["cutoff"])
    assert sum(r["cutoff"] for r in rows) == len(lost)


def report(root, banks):
    rows, dist, pairs = [], [], []
    seen, starts = {}, {}
    for group in GROUPS:
        for arm in ("fixed", "cool", "greedy", "top3"):
            docs = collect(root, "trials", arm, group, TEST)
            for d in docs:
                key = d["seed"], d["task"]
                assert seen.setdefault(key, d["env"]) == d["env"]
                rows.append(inspect(d, banks))
                dist.extend(decisions(d))
                if d["seed"] in PROBE:
                    starts[arm, d["seed"], d["task"]] = d
            print("verified", arm, group, len(docs), flush=True)
    time_limits(root, rows)
    for group in GROUPS:
        for arm in ARMS:
            for p in collect(root, "probes", arm, group, PROBE):
                pair = verify_probe(starts[arm, p["seed"], p["task"]], p)
                if pair is not None:
                    pairs.append(pair)
    probe_cutoffs(root)
    for name, table in (
        ("flights", rows),
        ("decisions", dist),
        ("interventions", pairs),
        ("probe_summary", probe_summary(pairs)),
        ("summary", summarize(rows)),
        ("concentration", concentration(dist)),
        ("paired", comparisons(rows, TEST)),
    ):
        save_table(root / (name + ".csv"), list(table))
    shared = root / "shared"
    common = [r for r in rows if r["arm"] == "greedy" and r["seed"] in PROBE]
    for arm in ARMS[1:]:
        for group in GROUPS:
            identical = {("trials", arm, group): banks["trials", "greedy", group]}
            for d in collect(shared, "trials", arm, group, PROBE):
                assert d["env"] == seen[d["seed"], d["task"]]
                common.append(inspect(d, identical))
    time_limits(shared, [r for r in common if r["arm"] != "greedy"])
    save_table(shared / "flights.csv", common)
    save_table(shared / "summary.csv", list(summarize(common)))
    save_table(shared / "paired.csv", list(comparisons(common, PROBE)))
    print(
        "verified",
        len(rows),
        "primary flights",
        sum(r["steps"] for r in rows),
        "decisions",
        len(pairs),
        "mode probes",
        len(common),
        "shared-bank flights",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--phase", choices=("training", "trials", "all"), default="all")
    args = parser.parse_args()
    if args.phase != "trials":
        training(args.folder)
    if args.phase != "training":
        report(args.folder, load_banks(args.folder))

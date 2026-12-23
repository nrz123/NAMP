"""Verify completed controls and censored attempts. Rebuild R217 tables from archives."""

import argparse
import gzip
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight209 import save_table
from benchmarks.flight216 import decisions
from experiments.flight216_run import controls
from experiments.flight217 import ARMS, ROOT, SOURCE, TEST, config, study
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save
from scenarios.flight203 import TASKS, Flight


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checkpoint(folder, before, end, restore):
    """Deduplicate unchanged R216 tree prefix. If old nodes changed, retain full snapshot."""
    path = folder / "learned.json.gz"
    delta = folder / "continuation.json.gz"
    if delta.exists():
        patch = read(delta)
        assert patch["source"] == digest(before)
        raw = (
            patch["head"].encode() + before[patch["lo"] : patch["hi"]] + patch["tail"].encode()
        )
    else:
        raw = gzip.decompress(path.read_bytes())
        assert digest(raw) == end["state_sha256"]
        lo = before.index(b'"tree":[') + len(b'"tree":[')
        hi = before.index(b'],"updates":', lo)
        first = raw.index(b'"tree":[') + len(b'"tree":[')
        if raw[first : first + hi - lo] != before[lo:hi]:
            lo = hi = first = 0
        patch = dict(
            source=digest(before),
            lo=lo,
            hi=hi,
            head=raw[:first].decode(),
            tail=raw[first + hi - lo :].decode(),
        )
        _save(delta, patch)
        assert raw == patch["head"].encode() + before[lo:hi] + patch["tail"].encode()
    assert digest(raw) == end["state_sha256"]
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == raw
    elif restore:
        with path.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=3, mtime=0))


def training(root, restore=False):
    rows = []
    for group in ("a", "b"):
        before = gzip.decompress((SOURCE / group / "learned.json.gz").read_bytes())
        start = read(SOURCE / group / "training.json.gz")["end"]
        assert digest(before) == start["state_sha256"]
        for arm in ARMS:
            folder = root / arm / group
            data = read(folder / "training.json.gz")
            end = data["end"]
            assert all(data[k] == v for k, v in study.metadata(arm, group, start).items())
            episodes = data["episodes"]
            assert [(e["seed"], e["task"]) for e in episodes] == study.tasks(group)
            assert all(
                0 < n <= CAP and 0 < cpu <= LIMIT for e in episodes for n, cpu in e["costs"]
            )
            pairs = sum(len(e["window"]["pairs"]) for e in episodes)
            updates = sum(len(e["window"]["updates"]) for e in episodes)
            assert end["visits"] == start["visits"] + 2 * pairs
            assert end["c_updates"] == start["c_updates"] + updates
            assert end["branches"] == start["branches"] + len(episodes)
            if not updates:
                assert end["c_sha256"] == start["c_sha256"]
            # Reconstruct the two original probe positions of trajectory.collect.
            assert config(arm).probes == 2 and Flight.limit == 16
            steps = samples = overlap = 0
            for ep in episodes:
                if ep["cutoff"]:
                    continue
                window = ep["window"]
                flags = [any(s["paths"]) for s in window["steps"]]
                picked = flags[(window["branch"] - 1) % 8 :: 8]
                steps += sum(flags)
                samples += len(picked)
                overlap += sum(picked)
            checkpoint(folder, before, end, restore)
            rows.append(
                dict(
                    arm=arm,
                    group=group,
                    episodes=len(episodes),
                    cutoffs=sum(bool(e["cutoff"]) for e in episodes),
                    priors=sum(e["metrics"].get("prior_calls", 0) for e in episodes),
                    pairs=pairs,
                    updates=updates,
                    new_visits=2 * pairs,
                    new_contexts=end["contexts"] - start["contexts"],
                    coarse_steps=steps,
                    probes=samples,
                    coarse_probes=overlap,
                    start=start["state_sha256"],
                    end=end["state_sha256"],
                )
            )
    save_table(root / "training.csv", rows)


def inspect(d):
    seed, task, arm = d["seed"], d["task"], d["arm"]
    e = Flight(seed, task)
    log, stop = d["log"], d["stop"]
    if stop:
        assert stop["step"] == len(log) + 1 <= e.limit and not d["event"]
        assert 0 <= stop["calls"] <= CAP and stop["reason"] in ("cpu", "calls")
        assert stop["reason"] != "calls" or stop["calls"] == CAP
    else:
        assert d["event"] or len(log) == e.limit
    depths, nodes, scales, masses, upper, moved = [], [], [], [], [], []
    for s in log:
        assert not e.event(e.s) and 0 < s["calls"] <= CAP and 0 < s["cpu"] <= LIMIT
        assert np.allclose(e.step(s["action"]), s["state"], rtol=0, atol=1e-10)
        contacts, policy = s["contacts"], s["policy"]
        assert len(policy) == len(contacts) and 3 <= len(contacts) <= 6
        for k, r in enumerate(policy):
            assert r["free"] == (k < 3) and r["error"] < 1e-9
            assert 0 < r["nodes"] <= config(arm).budget_cap
            w = np.asarray(r["weights"])
            assert len(w) == len(controls(r)) and np.all(w >= 0) and np.isfinite(w).all()
            assert abs(sum(w) - bool(r["live"])) < 1e-10
            if r["free"] and r["live"]:
                z = np.array(r["scores"])[r["live"]]
                expected = np.exp((z - max(z)) / 0.06)
                assert np.allclose(w[r["live"]], expected / sum(expected), atol=1e-12, rtol=0)
        depths.append(contacts[0][0][2])
        nodes.append(policy[0]["nodes"])
        scales.append(any(len(c) > 1 for c in contacts))
        masses.append(max(v[0] for c in contacts for v in c))
        upper.append(any(v[0] > 0 for c in contacts for v in c[1:]))
        moved.append(any(v[0] > 0 and not v[1] for c in contacts for v in c[1:]))
    assert e.event(e.s) == d["event"]
    reason = stop["reason"] if stop else ""
    first = masses[0] if log else 0
    return dict(
        seed=seed,
        task=task,
        arm=arm,
        steps=len(log),
        completed=int(not stop),
        success=int(d["event"] == 1),
        z_exit=int(abs(e.s[2]) >= 1),
        exit=int(d["event"] == -1),
        timeout=int(not d["event"] and not stop),
        stop=reason,
        cpu_cut=int(reason == "cpu"),
        calls_cut=int(reason == "calls"),
        first_nodes=nodes[0] if log else None,
        first_depth=depths[0] if log else None,
        peak_nodes=max((r["nodes"] for s in log for r in s["policy"]), default=None),
        first_scale=int(any(scales[:1])),
        coarse=int(any(scales)),
        first_hit=int(first > 0),
        first_material=int(first >= 0.01),
        reached=int(any(masses)),
        upper=int(any(upper)),
        moved=int(any(moved)),
        calls=sum(s["calls"] for s in log),
        cpu=sum(s["cpu"] for s in log),
        cut_calls=stop["calls"] if stop else 0,
        cut_elapsed=stop["elapsed"] if stop else 0,
    )


def avg(x):
    xs = [v for v in x if v is not None]
    return mean(xs) if xs else None


COUNTS = "completed success z_exit exit timeout cpu_cut calls_cut first_scale coarse first_hit first_material reached upper moved".split()


def summarize(rows, actions, arm, task):
    group = [r for r in rows if r["arm"] == arm and task in ("all", r["task"])]
    good = [
        r
        for r in actions
        if r["arm"] == arm and task in ("all", r["task"]) and r["informative"]
    ]
    steps = sum(r["steps"] for r in group)
    return dict(
        arm=arm,
        task=task,
        n=len(group),
        **{k: sum(r[k] for r in group) for k in COUNTS},
        first_done=sum(r["steps"] > 0 for r in group),
        nodes=avg(r["first_nodes"] for r in group),
        depth=avg(r["first_depth"] for r in group),
        max_nodes=max((r["peak_nodes"] or 0 for r in group), default=0),
        steps=steps,
        calls=sum(r["calls"] for r in group) / steps if steps else None,
        ms=1000 * sum(r["cpu"] for r in group) / steps if steps else None,
        informative=len(good),
        **{
            k: avg(r[k] for r in good)
            for k in (
                "good_mass1",
                "good_mass2",
                "good_mass3",
                "good_top1",
                "good_top3",
                "max1",
                "max3",
            )
        },
    )


def paired(rows, seeds):
    by = {(r["arm"], r["seed"], r["task"]): r for r in rows}
    rng = np.random.default_rng(217)
    indices = np.arange(len(seeds))
    picks = np.hstack(
        [rng.choice(ids, (20000, len(ids))) for ids in (indices[::2], indices[1::2])]
    )
    for arm in ARMS[1:]:
        for metric in ("success", "completed", "coarse", "reached", "z_exit"):
            a = np.array(
                [[by[arm, c, t][metric] - by["10", c, t][metric] for t in TASKS] for c in seeds]
            )
            lo, hi = np.quantile(a.mean(axis=1)[picks].mean(axis=1), [0.025, 0.975])
            yield dict(
                arm=arm,
                metric=metric,
                gains=int((a > 0).sum()),
                losses=int((a < 0).sum()),
                diff=a.mean(),
                lo=lo,
                hi=hi,
            )


def matched(rows):
    # Separate losses on interrupted flights from losses when both controllers
    # finished. This restricted sample is descriptive, not a causal estimate.
    index = {(r["arm"], r["seed"], r["task"]): r for r in rows}
    for arm in ARMS[1:]:
        pairs = [(index["10", r["seed"], r["task"]], r) for r in rows if r["arm"] == arm]
        both = [(b, r) for b, r in pairs if b["completed"] and r["completed"]]
        for metric in ("success", "reached", "coarse", "upper", "z_exit"):
            yield dict(
                arm=arm,
                metric=metric,
                both=len(both),
                base=sum(b[metric] for b, r in both),
                raised=sum(r[metric] for b, r in both),
                gain=sum(r[metric] > b[metric] for b, r in both),
                loss=sum(r[metric] < b[metric] for b, r in both),
                base_observed_if_raised_cut=sum(
                    b[metric] for b, r in pairs if not r["completed"]
                ),
            )


def evaluate(root, seeds):
    rows, actions, envs = [], [], {}
    hashes = {
        g: read(SOURCE / g / "training.json.gz")["end"]["state_sha256"] for g in ("a", "b")
    }
    for arm in ARMS:
        path = root / f"trials_{arm}.json.gz"
        archive = (
            read(path)
            if path.exists()
            else [
                read(root / "trials" / arm / f"{c}_{t}.json.gz") for c in seeds for t in TASKS
            ]
        )
        assert [(d["seed"], d["task"]) for d in archive] == [
            (c, t) for c in seeds for t in TASKS
        ]
        for d in archive:
            c, t = d["seed"], d["task"]
            assert d["arm"] == arm and d["checkpoint"] == hashes[stream(c)]
            assert d["env"] == envs.setdefault((c, t), d["env"])
            rows.append(inspect(d))
            if not d["stop"]:
                actions.extend(decisions(d))
        if not path.exists():
            _save(path, archive)
    out = [summarize(rows, actions, a, t) for t in ("all", *TASKS) for a in ARMS]
    save_table(root / "flights.csv", rows)
    save_table(root / "summary.csv", out)
    save_table(root / "paired.csv", list(paired(rows, seeds)))
    save_table(root / "matched.csv", list(matched(rows)))
    _save(root / "decisions.json.gz", actions)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args()
    training(args.folder, args.restore)
    evaluate(args.folder, TEST)

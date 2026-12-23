"""Audit R218. Verify training and all recorded actions, rebuild the paired tables."""

import argparse
import gzip
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table
from benchmarks.flight216 import decisions
from benchmarks.flight217 import avg, checkpoint, summarize
from experiments import flight217
from experiments.flight216_run import controls, mode
from experiments.flight218 import ARMS, ROOT, SOURCE, TEST, config, study
from experiments.flight218_run import PROBES
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save
from scenarios.flight203 import TASKS, Flight


def training(root, restore=False):
    result = []
    for group in ("a", "b"):
        folder = SOURCE / group
        start = read(folder / "training.json.gz")["end"]
        parent = gzip.decompress((flight217.SOURCE / group / "learned.json.gz").read_bytes())
        checkpoint(folder, parent, start, True)
        before = gzip.decompress((folder / "learned.json.gz").read_bytes())
        for arm in ARMS:
            dest = root / arm / group
            data = read(dest / "training.json.gz")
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
            probes = overlap = steps = 0
            for e in episodes:
                if e["cutoff"]:
                    assert not e["window"]["pairs"] and not e["window"]["updates"]
                    continue
                window = e["window"]
                scaled = [any(s["paths"]) for s in window["steps"]]
                picked = scaled[(window["branch"] - 1) % 8 :: 8]
                steps += sum(scaled)
                probes += len(picked)
                overlap += sum(picked)
            checkpoint(dest, before, end, restore)
            result.append(
                dict(
                    arm=arm,
                    group=group,
                    episodes=len(episodes),
                    cutoffs=sum(bool(e["cutoff"]) for e in episodes),
                    priors=sum(e["metrics"].get("prior_calls", 0) for e in episodes),
                    coarse_steps=steps,
                    probes=probes,
                    coarse_probes=overlap,
                    pairs=pairs,
                    updates=updates,
                    new_visits=2 * pairs,
                    contexts=end["contexts"] - start["contexts"],
                    c_before=start["c_updates"],
                    c_after=end["c_updates"],
                    puct_before=start["visits"],
                    puct_after=end["visits"],
                    start=start["state_sha256"],
                    end=end["state_sha256"],
                )
            )
    save_table(root / "training.csv", result)


def replay(d):
    e = Flight(d["seed"], d["task"])
    stop = d["stop"]
    if stop:
        assert stop["step"] == len(d["log"]) + 1 <= e.limit and not d["event"]
        assert 0 <= stop["calls"] <= CAP and stop["reason"] in ("cpu", "calls")
        assert stop["reason"] != "calls" or stop["calls"] == CAP
    else:
        assert d["event"] or len(d["log"]) == e.limit
    for s in d["log"]:
        assert not e.event(e.s) and 0 < s["calls"] <= CAP and 0 < s["cpu"] <= LIMIT
        assert np.allclose(e.step(s["action"]), s["state"], atol=1e-10, rtol=0)
    assert e.event(e.s) == d["event"]
    return e


def verify_policy(r, arm, k):
    assert r["free"] == (k < 3) and r["error"] <= 1e-9
    assert 0 < r["nodes"] <= config(arm).budget_cap
    assert r["widths"][0] == 1 and sum(r["widths"]) <= r["nodes"]
    assert 0 <= r["pruned"] <= 1 + 1e-9
    w = np.array(r["weights"])
    assert len(w) == len(controls(r)) and np.isfinite(w).all() and (w >= 0).all()
    assert abs(sum(w) - bool(r["live"])) < 1e-10
    if not r["live"]:
        return
    if not r["free"]:
        assert max(w) == 1
        return
    z = np.array(r["scores"])
    ids = sorted(r["live"], key=lambda i: -z[i])
    if arm in ("B", "D", "E"):
        ids = [i for i in ids if z[i] >= z[ids[0]] - 0.1]
    if arm in ("D", "E"):
        ids = ids[:3]
    target = np.zeros_like(w)
    exp = np.exp((z[ids] - z[ids[0]]) / 0.06)
    target[ids] = exp / sum(exp)
    assert np.allclose(w, target, rtol=0, atol=1e-12)


def inspect(d):
    arm = d["arm"]
    e = replay(d)
    log, stop = d["log"], d["stop"]
    for s in log:
        assert 3 <= len(s["contacts"]) == len(s["policy"]) <= 6
        for k, r in enumerate(s["policy"]):
            verify_policy(r, arm, k)
    masses = [max(v[0] for c in s["contacts"] for v in c) for s in log]
    scaled = [any(len(c) > 1 for c in s["contacts"]) for s in log]
    upper = [v for s in log for c in s["contacts"] for v in c[1:] if v[0] > 0]
    first = masses[0] if log else 0
    policy = log[0]["policy"][0] if log else None
    reason = stop["reason"] if stop else ""
    return dict(
        seed=d["seed"],
        task=d["task"],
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
        first_nodes=policy["nodes"] if log else None,
        first_width=(policy["widths"] + [0])[1] if log else None,
        first_live=len(policy["live"]) if log else None,
        first_kept=sum(w > 0 for w in policy["weights"]) if log else None,
        first_pruned=policy["pruned"] if log else None,
        first_full=int(policy["nodes"] == 20) if log else None,
        first_depth=log[0]["contacts"][0][0][2] if log else None,
        peak_nodes=max((r["nodes"] for s in log for r in s["policy"]), default=None),
        first_scale=int(any(scaled[:1])),
        coarse=int(any(scaled)),
        scale_steps=sum(scaled),
        first_hit=int(first > 0),
        first_material=int(first >= 0.01),
        reached=int(any(masses)),
        upper=int(bool(upper)),
        moved=int(any(not v[1] for v in upper)),
        calls=sum(s["calls"] for s in log),
        cpu=sum(s["cpu"] for s in log),
        cut_calls=stop["calls"] if stop else 0,
        cut_elapsed=stop["elapsed"] if stop else 0,
    )


def paired(rows):
    by = {(r["arm"], r["seed"], r["task"]): r for r in rows}
    rng = np.random.default_rng(218)
    ids = np.arange(len(TEST))
    picks = np.hstack([rng.choice(i, (20000, len(i))) for i in (ids[::2], ids[1::2])])
    for arm, base in [(a, "A") for a in ARMS[1:]] + [("D", "B"), ("E", "D")]:
        for metric in (
            "success",
            "completed",
            "coarse",
            "reached",
            "upper",
            "first_hit",
            "z_exit",
        ):
            pairs = [(by[base, c, t], by[arm, c, t]) for c in TEST for t in TASKS]
            delta = np.array([r[metric] - b[metric] for b, r in pairs])
            samples = delta.reshape(len(TEST), -1).mean(axis=1)[picks].mean(axis=1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            both = [(b, r) for b, r in pairs if b["completed"] and r["completed"]]
            yield dict(
                arm=arm,
                base=base,
                metric=metric,
                gains=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                diff=delta.mean(),
                lo=lo,
                hi=hi,
                both=len(both),
                base_both=sum(b[metric] for b, r in both),
                arm_both=sum(r[metric] for b, r in both),
            )


def archive(root, arm, phase, seeds):
    path = root / f"{phase}_{arm}.json.gz"
    items = (
        read(path)
        if path.exists()
        else [read(root / phase / arm / f"{c}_{t}.json.gz") for c in seeds for t in TASKS]
    )
    assert [(d["seed"], d["task"], d["arm"]) for d in items] == [
        (c, t, arm) for c in seeds for t in TASKS
    ]
    if not path.exists():
        _save(path, items)
    return items


def evaluate(root):
    rows, actions, envs = [], [], {}
    for arm in ARMS:
        hashes = {
            g: read(root / arm / g / "training.json.gz")["end"]["state_sha256"]
            for g in ("a", "b")
        }
        for d in archive(root, arm, "trials", TEST):
            c, t = d["seed"], d["task"]
            assert d["checkpoint"] == hashes[stream(c)]
            assert d["env"] == envs.setdefault((c, t), d["env"])
            rows.append(inspect(d))
            if not d["stop"]:
                actions.extend(decisions(d))
    summary = []
    for t in ("all", *TASKS):
        for arm in ARMS:
            out = summarize(rows, actions, arm, t)
            group = [r for r in rows if r["arm"] == arm and t in ("all", r["task"])]
            for k in ("first_width", "first_live", "first_kept", "first_pruned", "first_full"):
                out[k] = avg(r[k] for r in group)
            out["coarse_step_rate"] = sum(r["scale_steps"] for r in group) / out["steps"]
            labels = [
                r
                for r in actions
                if r["arm"] == arm and t in ("all", r["task"]) and r["informative"]
            ]
            out["better"] = sum(r["good_mass3"] > r["good_mass1"] + 1e-10 for r in labels)
            out["worse"] = sum(r["good_mass3"] < r["good_mass1"] - 1e-10 for r in labels)
            out["strict_rise"] = sum(
                r["good_mass3"] > r["good_mass2"] + 1e-10
                and r["good_mass2"] > r["good_mass1"] + 1e-10
                for r in labels
            )
            out["concentrated_good"] = sum(r["good_mass3"] >= 0.95 for r in labels)
            out["concentrated"] = sum(r["concentrated"] for r in labels)
            out["kept_percent"] = avg(
                r["first_kept"] / r["first_live"] for r in group if r["first_live"]
            )
            summary.append(out)
    save_table(root / "flights.csv", rows)
    save_table(root / "summary.csv", summary)
    save_table(root / "paired.csv", list(paired(rows)))
    _save(root / "decisions.json.gz", actions)


def verify_probe(d, probe):
    assert d["checkpoint"] == probe["checkpoint"]
    if not d["log"]:
        assert not probe["results"]
        return None
    s = d["log"][0]
    actions = [mode(s["policy"][k]) for k in (0, 2)]
    if None in actions:
        for branch in probe["results"].values():
            if isinstance(branch, dict):
                replay(branch)
        return None
    chosen = {"main": d}
    for k, a in zip(("0", "2"), actions, strict=True):
        branch = probe["results"][k]
        if isinstance(branch, str):
            branch = chosen[branch]
        else:
            assert all(
                branch[name] == d[name] for name in ("seed", "arm", "task", "checkpoint", "env")
            )
            replay(branch)
        if branch["log"]:
            assert tuple(branch["log"][0]["action"]) == a
        chosen[k] = branch
    return dict(
        seed=d["seed"],
        task=d["task"],
        arm=d["arm"],
        changed=int(actions[0] != actions[1]),
        first=int(chosen["0"]["event"] == 1),
        third=int(chosen["2"]["event"] == 1),
        cut1=int(bool(chosen["0"]["stop"])),
        cut3=int(bool(chosen["2"]["stop"])),
    )


def interventions(root):
    rows, summary = [], []
    for arm in ARMS:
        main = archive(root, arm, "trials", TEST)
        sample = archive(root, arm, "probes", PROBES)
        for d, p in zip(main[: len(sample)], sample, strict=True):
            r = verify_probe(d, p)
            if r is not None:
                rows.append(r)
        a = [r for r in rows if r["arm"] == arm]
        complete = [r for r in a if not (r["cut1"] or r["cut3"])]
        summary.append(
            dict(
                arm=arm,
                total=len(sample),
                available=len(a),
                **{
                    name: sum(r[name] for r in a)
                    for name in ("changed", "first", "third", "cut1", "cut3")
                },
                both=len(complete),
                first_both=sum(r["first"] for r in complete),
                third_both=sum(r["third"] for r in complete),
                improved=sum(r["third"] > r["first"] for r in complete),
                lost=sum(r["third"] < r["first"] for r in complete),
            )
        )
    save_table(root / "interventions.csv", rows)
    save_table(root / "probe_summary.csv", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--phase", choices=("training", "trials", "probes", "all"), default="all")
    args = ap.parse_args()
    if args.phase in ("all", "training"):
        training(args.folder, args.restore)
    if args.phase in ("all", "trials"):
        evaluate(args.folder)
    if args.phase in ("all", "probes"):
        interventions(args.folder)

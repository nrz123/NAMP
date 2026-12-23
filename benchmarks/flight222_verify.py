"""Independent trajectory replay, graph widths and paired R222 comparisons."""

import argparse
import gzip
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight221_verify import check_flight, save, summarize
from benchmarks.flight222_support import check
from experiments.flight222 import ARMS, TEST, study
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from scenarios.flight203 import TASKS


def checkpoint(folder):
    meta = read(folder / "training.json.gz")
    raw = gzip.decompress((folder / "learned.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == meta["end"]["state_sha256"]
    return meta


def training(root):
    rows = []
    models = {}
    for g in "ab":
        start = checkpoint(root / "start" / g)["end"]
        for arm in ARMS:
            m = checkpoint(root / "training" / arm / g)
            assert all(m[k] == v for k, v in study.metadata(arm, g, start).items())
            ep = m["episodes"]
            assert [(e["seed"], e["task"]) for e in ep] == study.tasks(g)
            assert not set(TEST).intersection(e["seed"] for e in ep)
            end = m["end"]
            models[arm, g] = end["state_sha256"]
            pairs = [q for e in ep for q in e["window"]["pairs"]]
            updates = sum(len(e["window"]["updates"]) for e in ep)
            assert end["visits"] == start["visits"] + 2 * len(pairs)
            assert end["branches"] == start["branches"] + len(ep)
            assert end["c_updates"] == start["c_updates"] + updates
            assert (end["c_sha256"] != start["c_sha256"]) == bool(updates)
            assert all(0 < n <= CAP and 0 < t <= LIMIT for e in ep for n, t in e["costs"])
            assert all(
                not e["window"]["updates"] and not e["window"]["pairs"]
                for e in ep
                if e["cutoff"]
            )
            rows.append(
                dict(
                    arm=arm,
                    stream=g,
                    windows=len(ep),
                    cut=sum(bool(e["cutoff"]) for e in ep),
                    pairs=len(pairs),
                    ties=sum(abs(q["gap"]) <= m["config"]["rank_min"] for q in pairs),
                    c_start=start["c_updates"],
                    c_end=end["c_updates"],
                    updates=updates,
                    visits_start=start["visits"],
                    visits_end=end["visits"],
                    parent=start["state_sha256"],
                    final=end["state_sha256"],
                )
            )
    save(root / "training.csv", rows)
    return models


def depth(m, t):
    return max((i for i, x in enumerate(m) if x >= t), default=0)


def step_row(d, i, s):
    policy = s["policy"]
    for p in policy:
        for m in p["mass"]:
            assert 1 <= len(m) <= 13 and abs(m[0] - 1) < 1e-9
            assert all(-1e-10 <= y <= x + 1e-9 for x, y in zip(m, m[1:]))
        assert len(p["widths"]) == len(p["mass"][0])
        assert len(p["contacts"]) == len(p["groups"]) == len(p["mass"])
        for c, (x, v, r, xv) in zip(p["contacts"], p["groups"]):
            assert 0 < max(x, v) <= xv <= c[3] and 0 < r <= c[3]
    a = policy[0]
    fine = a["mass"][0]
    x, v, r, xv = a["groups"][0]
    counts = [c[3] for p in policy for c in p["contacts"]]
    mets = s["metrics"]
    upper = [m for p in policy for m in p["mass"][1:]]
    if d["arm"] != "limited":
        assert not mets["conditional_skipped"]
    return dict(
        arm=d["arm"],
        seed=d["seed"],
        task=d["task"],
        step=i + 1,
        fine=a["nodes"],
        x=x,
        v=v,
        r=r,
        xv=xv,
        first_all=sum(c[3] for c in a["contacts"]),
        fine_passes=sum(p["nodes"] for p in policy),
        passes=len(policy),
        all_passes=sum(counts),
        max_nodes=max(counts),
        full=int(a["nodes"] == 20),
        depth=len(fine) - 1,
        depth01=depth(fine, 0.01),
        depth05=depth(fine, 0.05),
        depth10=depth(fine, 0.10),
        area=sum(fine[1:]),
        mass1=fine[1] if len(fine) > 1 else 0.0,
        mass2=fine[2] if len(fine) > 2 else 0.0,
        mass3=fine[3] if len(fine) > 3 else 0.0,
        beyond2=int(max(a["span"]) > 2),
        position_beyond2=int(max(a["span"][:3]) > 2),
        skipped_mass=a["removed"],
        coarse=int(bool(upper)),
        levels=max(map(len, s["paths"])),
        upper_depth=max([len(m) - 1 for m in upper], default=0),
        upper_depth01=max([depth(m, 0.01) for m in upper], default=0),
        upper_hit=int(any(k[0] > 0 for p in policy for k in p["contacts"][1:])),
        fine_hit=int(any(p["contacts"][0][0] > 0 for p in policy)),
        terminal_mass_error=max(p["error"] for p in policy),
        cpu=s["cpu"],
        calls=s["calls"],
        **mets,
    )


def paired(rows):
    rng = np.random.default_rng(222)
    draws = np.column_stack(
        [rng.choice(np.arange(k, len(TEST), 2), (20000, len(TEST) // 2)) for k in (0, 1)]
    )
    out = []
    for a in ARMS[1:]:
        for name in [
            "success",
            "boundary",
            "height",
            "completed",
            "coarse",
            "positive",
            "upper",
            "coarse_only",
            "meaningful",
            "cpu_cut",
            "calls_cut",
            "timeout",
            "calls",
            "cpu",
        ]:
            x, y = [
                np.array([[rows[arm, s, t][name] for t in TASKS] for s in TEST])
                for arm in ("split", a)
            ]
            d = y - x
            if name in ("calls", "cpu"):
                old = x.sum(axis=1)[draws].sum(axis=1)
                new = y.sum(axis=1)[draws].sum(axis=1)
                samples = 100 * (new / old - 1)
                result = 100 * (y.sum() / x.sum() - 1)
                unit = "percent"
            else:
                samples = 100 * d.mean(axis=1)[draws].mean(axis=1)
                result = 100 * d.mean()
                unit = "pp"
            low, high = np.percentile(samples, [2.5, 97.5])
            out.append(
                dict(
                    arm=a,
                    metric=name,
                    unit=unit,
                    change=result,
                    low=low,
                    high=high,
                    increases=int((d > 0).sum()),
                    decreases=int((d < 0).sum()),
                )
            )
    return out


def main(root):
    check(root)
    models = training(root)
    index = {}
    stepdata = []
    match = []
    for s in TEST:
        for t in TASKS:
            ds = {}
            for a in ARMS:
                d = ds[a] = read(root / "trials" / a / f"{s}_{t}.json.gz")
                assert (d["arm"], d["task"], d["seed"], d["checkpoint"]) == (
                    a,
                    t,
                    s,
                    models[a, stream(s)],
                )
                index[a, s, t], _ = check_flight(d)
                stepdata.extend(step_row(d, i, row) for i, row in enumerate(d["log"]))
            assert len({d["env"] for d in ds.values()}) == 1
            for a in ARMS[1:]:
                for i, (u, v) in enumerate(zip(ds["split"]["log"], ds[a]["log"])):
                    eq = {
                        k: u[k] == v[k]
                        for k in ("action", "paths", "values", "policy", "state", "calls")
                    }
                    if models[a, stream(s)] == models["split", stream(s)] and a == "exact":
                        assert all(eq.values())
                    match.append(
                        dict(
                            seed=s,
                            task=t,
                            arm=a,
                            step=i + 1,
                            **{k: int(b) for k, b in eq.items()},
                            ref_calls=u["calls"],
                            new_calls=v["calls"],
                            ref_cpu=u["cpu"],
                            new_cpu=v["cpu"],
                        )
                    )
                    if not eq["action"]:
                        break
                    assert eq["state"]
    gains = []
    for a in ARMS[1:]:
        for event in ("coarse", "upper", "positive", "coarse_only"):
            new = [
                (index["split", s, t], index[a, s, t])
                for s in TEST
                for t in TASKS
                if not index["split", s, t][event] and index[a, s, t][event]
            ]
            gains.append(
                dict(
                    arm=a,
                    event=event,
                    gained=len(new),
                    upper=sum(v["upper"] for _, v in new),
                    positive=sum(v["positive"] for _, v in new),
                    ref_success=sum(u["success"] for u, _ in new),
                    new_success=sum(v["success"] for _, v in new),
                )
            )
    save(root / "gains.csv", gains)
    save(root / "common_prefix.csv", match)
    save(root / "paired.csv", paired(index))
    save(root / "flights.csv", list(index.values()))
    save(root / "steps.csv", stepdata)
    summary = []
    counts = []
    for a in ARMS:
        fr = [r for r in index.values() if r["arm"] == a]
        summary.append(summarize(fr))
        summary.extend(summarize([r for r in fr if r["task"] == t]) for t in TASKS)
        print(summary[-8], flush=True)
        for kind in ("first", "all", "coarse", "fine_only"):
            rows = [
                r
                for r in stepdata
                if r["arm"] == a
                and (
                    kind == "all"
                    or (kind == "first" and r["step"] == 1)
                    or (kind == "coarse" and r["coarse"])
                    or (kind == "fine_only" and not r["coarse"])
                )
            ]
            if not rows:
                continue
            avg = {
                k: mean(r[k] for r in rows)
                for k in rows[0]
                if k not in ("seed", "task", "step", "arm")
            }
            counts.append(dict(arm=a, sample=kind, n=len(rows), **avg))
    save(root / "summary.csv", summary)
    save(root / "graph.csv", counts)
    print(
        "Verified",
        len(index),
        "flights,",
        len(stepdata),
        "executions. Max mass error",
        max(r["terminal_mass_error"] for r in stepdata),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)

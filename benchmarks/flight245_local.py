"""Offline R245 route, recovery cost and confidence audit on common future winds."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight243_local import witnesses
from benchmarks.flight244_effects import intervals
from benchmarks.flight244_local import DRAWS, follow, observe, save
from benchmarks.flight245 import ARMS, COLUMNS, SEEDS, STRESS
from namp.timed_review import corrections
from scenarios.flight245 import RecoveryFlight


class Switched:
    """Rebuild the locked action and switch only after measuring the first state."""

    def __init__(self, primary, other):
        self.primary = primary
        self.other = other
        self.remaining = primary.remaining

    def action(self, guidance, state, index):
        if index == 0:
            return self.primary.action(guidance, state)
        return self.other.action(guidance, state, index - 1)


def replay(env, g, z):
    left = env.limit - env.steps
    assert abs(g.scale - z["scale"]) < 1e-10
    wind = g.sequence(env.s, left)
    opts = list(corrections(left))
    tails = list(corrections(left - 1))
    calls = extra = 0
    for r in z["reviews"]:
        f = opts[r["j"]]
        before = env.calls
        y, gap = follow(env, g, f, wind)
        calls += env.calls - before - 2
        np.testing.assert_array_equal(y, r["y"])
        np.testing.assert_allclose(gap, r["gap"], rtol=0, atol=1e-10)
        for sign, b, e, h, c in r["backups"]:
            before = env.calls
            y2, gap2 = follow(env, g, Switched(f, tails[b]), wind[sign : sign + 1])
            assert env.calls - before - 1 == c
            assert y2[0] == e and abs(gap2[0] - h) < 1e-10
            extra += c
    assert calls == z["calls"] and extra == z["backup_calls"]


def collect(data):
    scenes = dict(courses())
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if not any("local" in read(r) for r in seq):
            continue
        env = scenes[scene](seed, task)
        env.call_budget = 8000
        g = RecoveryFlight(env)
        expected = None
        for i, r in enumerate(seq):
            if r["cut"]:
                break
            env.begin()
            g.observe(env.s, expected)
            local = read(r).get("local")
            if local:
                witnesses(env, g, expected, local)
                z = local.get("recovery", {})
                if z:
                    replay(env, g, z)
                offset = (
                    710000000
                    + (
                        (seed - SEEDS.start) * 16
                        + list(scenes).index(scene) * 2
                        + int(task == "still")
                    )
                    * 256
                    + i * DRAWS
                )
                nxt = seq[i + 1] if i + 1 < len(seq) else None
                for m in observe(env, g, expected, local, offset):
                    j = m["option"]
                    prior = dict(z.get("priors", [])).get(j, "")
                    result = next((x for x in z.get("reviews", []) if x["j"] == j), {})
                    prob = result.get("held", prior)
                    safe = sum(
                        e == 1 and h >= 0.12 for _, _, e, h, _ in result.get("backups", [])
                    )
                    yield dict(
                        scene=scene,
                        seed=seed,
                        task=task,
                        arm=arm,
                        step=i + 1,
                        scope="primary" if seed in SEEDS else "replication",
                        reason=local["reason"],
                        next_full=int(nxt["full"])
                        if nxt and not nxt["cut"] and m["used"]
                        else "",
                        offset=offset,
                        **m,
                        rejected=int(local["accepted"] < 0),
                        prior=prior,
                        raw=sum(t == 1 for t in result["y"]) / 2 if result else "",
                        probability=prob,
                        value=result.get("value", prior),
                        backups=len(result.get("backups", [])),
                        safe_backups=safe,
                    )
            u = action(r)
            expected = env.predict(env.s, u)
            env.step(u)


def scores(rows):
    for scope in ("primary", "replication", "all"):
        for subset in ("accepted", "reviewed", "all_shortlisted"):
            part = [
                r
                for r in rows
                if r["arm"] == "R245"
                and (scope == "all" or r["scope"] == scope)
                and (subset != "accepted" or r["used"])
                and (subset != "reviewed" or r["raw"] != "")
            ]
            if not part:
                continue
            for key in ("prior", "probability", "raw"):
                if key == "raw" and subset != "reviewed":
                    continue
                p = np.array([r[key] for r in part])
                for observation in ("held", "new_wins"):
                    y = np.array([r[observation] for r in part]) / (
                        DRAWS if observation == "new_wins" else 1
                    )
                    # Average of individual Bernoulli losses, not a squared error on a proportion.
                    brier = np.mean(y * (1 - p) ** 2 + (1 - y) * p**2)
                    ece = 0
                    bins = np.minimum(9, (10 * p).astype(int))
                    for b in sorted(set(bins)):
                        sub = bins == b
                        ece += float(sub.mean() * abs(p[sub].mean() - y[sub].mean()))
                    yield dict(
                        scope=scope,
                        subset=subset,
                        estimate=key,
                        observation=observation,
                        n=len(p),
                        predicted=p.mean(),
                        observed=y.mean(),
                        brier=brier,
                        ece=ece,
                    )


def bins(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["arm"] == "R245" and r["used"]:
            groups[r["scope"], int(r["probability"] * 10)].append(r)
    for (scope, b), part in sorted(groups.items()):
        yield dict(
            scope=scope,
            low=b / 10,
            n=len(part),
            predicted=np.mean([r["probability"] for r in part]),
            actual=np.mean([r["held"] for r in part]),
            resampled=np.mean([r["new_wins"] for r in part]) / DRAWS,
        )


def run(folder, dest):
    rows = list(collect(trials(folder.glob("*.csv"), COLUMNS)))
    save(rows, dest)
    write(dest / "calibration.csv", list(scores(rows)))
    write(dest / "bins.csv", list(bins(rows)))
    groups = (("primary", SEEDS), ("replication", STRESS))
    contrasts = [
        dict(reference=arm, **r)
        for arm in ARMS[:-1]
        for r in intervals(dest, groups, (arm, "R245"))
    ]
    write(dest / "retention.csv", contrasts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.folder, args.dest)

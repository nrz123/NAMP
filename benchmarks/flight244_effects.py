"""Separate recovered successes, new losses and retention of chosen local policies."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight241_effects import read as table
from benchmarks.flight244 import COLUMNS, SEEDS, STRESS
from benchmarks.flight244_local import DRAWS

GROUPS = (("primary", SEEDS), ("replication", STRESS))
TRIO = ("R242", "R243", "R244")


def triples(folder):
    values = {
        (r["scene"], int(r["seed"]), r["task"], r["arm"]): r["outcome"]
        for r in table(folder, "episodes")
    }
    for scope, seeds in GROUPS:
        groups = Counter()
        for key in sorted({k[:3] for k in values if k[1] in seeds}):
            y = [values[(*key, a)] for a in TRIO]
            if not any(z in ("cpu", "calls") for z in y):
                groups[tuple(int(z == "success") for z in y)] += 1
        for i in range(8):
            pattern = tuple(map(int, f"{i:03b}"))
            yield dict(scope=scope, **dict(zip(TRIO, pattern)), n=groups[pattern])


def intervals(folder, groups=GROUPS, arms=("R243", "R244")):
    data = table(folder, "local")
    for scope, seeds in groups:
        local = [r for r in data if r["scope"] == scope and int(r["used"]) and r["arm"] in arms]
        weights = np.random.default_rng(244).multinomial(
            len(seeds), np.full(len(seeds), 1 / len(seeds)), 20000
        )
        for metric in ("next_full", "first", "first_safe", "first_three", "held", "new_wins"):
            values = np.zeros((len(seeds), 4))
            for r in local:
                if r[metric] == "":
                    continue
                i = int(r["seed"]) - seeds.start
                j = 0 if r["arm"] == arms[0] else 2
                values[i, j] += int(r[metric])
                values[i, j + 1] += DRAWS if metric == "new_wins" else 1
            sampled = weights @ values
            sampled = sampled[(sampled[:, 1] > 0) & (sampled[:, 3] > 0)]
            delta = 100 * (sampled[:, 2] / sampled[:, 3] - sampled[:, 0] / sampled[:, 1])
            lo, hi = np.quantile(delta, [0.025, 0.975])
            a, n, b, m = map(int, values.sum(axis=0))
            yield dict(
                scope=scope,
                measure=metric,
                before=a,
                prior_n=n,
                after=b,
                new_n=m,
                pp=round(100 * (b / m - a / n), 4),
                lo=round(lo, 4),
                hi=round(hi, 4),
            )


def allocation(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if arm != "R244":
            continue
        for r in seq:
            if r["cut"]:
                continue
            d = read(r)
            w = d.get("wind", {})
            u = w.get("duel")
            if not u:
                continue
            yield dict(
                scene=scene,
                seed=seed,
                task=task,
                step=r["step"],
                reason=u["reason"],
                total_draws=4 * (1 + len(u["samples"])),
                extra_calls=u["calls"],
                mean=u["mean"],
                se=u["se"],
                base=u["pair"][0],
                challenger=u["pair"][1],
                initial=u["initial"],
                choice=w["choice"],
                changed=int(u["initial"] != w["choice"]),
            )


def boundaries(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    scenes = dict(courses())
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if seq[-1]["event"] != "-1" or int(seq[-1]["post_hit"]):
            continue
        env = scenes[scene](seed, task)
        for r in seq:
            env.step(action(r))
        x, y, z, a, b, c = env.s[:6]
        assert env.event(env.s) < 0
        yield dict(
            scene=scene,
            seed=seed,
            task=task,
            arm=arm,
            step=env.steps,
            radius=np.hypot(x, y),
            height=abs(z),
            tilt=np.hypot(a, b),
            yaw=abs(c),
        )


def audit(folder):
    for name, fn in [
        ("triple", triples),
        ("retention", intervals),
        ("allocation", allocation),
        ("boundary", boundaries),
    ]:
        rows = list(fn(folder))
        if rows:
            write(folder / (name + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    audit(ap.parse_args().folder)

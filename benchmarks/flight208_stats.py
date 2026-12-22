"""以起点种子为簇，按 A/B 学习流分层，所有组和任务共用同一轮抽样。"""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from benchmarks.flight207_stats import ratio
from experiments.flight208_run import SPLITS
from scenarios.flight203 import TASKS


@lru_cache
def draws(split):
    n = len(SPLITS[split])
    rng = np.random.default_rng(208)
    w = np.ones((10001, n))
    for parity in (0, 1):
        m = n // 2
        w[1:, parity::2] = rng.multinomial(m, np.full(m, 1 / m), size=len(w) - 1)
    return w


def intervals(split, pairs, names):
    seeds = SPLITS[split]
    a = np.zeros((len(seeds), 1 + len(names)))
    for c, deltas in pairs:
        assert c in seeds
        a[c - seeds.start] += (1, *deltas)
    z = draws(split) @ a
    return {
        key: v
        for j, k in enumerate(names, 1)
        for key, v in zip((k, k + "_lo", k + "_hi"), ratio(z[:, j], z[:, 0]), strict=True)
    }


def group(rows, key):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    return by


def summarize(flights):
    summary, contrasts = [], []
    for split, bank in group(flights, "split").items():
        for label, pred in [
            ("all", lambda r: True),
            ("miss", lambda r: not r["hit"]),
            ("hit", lambda r: r["hit"]),
            ("far_miss", lambda r: not r["hit"] and r["distance"] >= 3.6),
            *((t, lambda r, t=t: r["task"] == t) for t in TASKS),
        ]:
            arms = group([r for r in bank if pred(r)], "mode")
            if not arms:
                continue
            for mode, rows in arms.items():
                steps = sum(r["steps"] for r in rows)
                sums = {
                    k: sum(r[k] for r in rows)
                    for k in (
                        "success",
                        "unsafe",
                        "timeout",
                        "passes",
                        "expansions",
                        "stops",
                        "stopped_steps",
                        "after0",
                        "after1",
                        "after2",
                        "fine_hits",
                        "fractional",
                        "stop_root",
                        "same_xyz",
                        "diff_pose",
                        "diff_velocity",
                        "diff_spin",
                        "only_velocity",
                        "fine_absent",
                        "lost_passes",
                        "restarted",
                    )
                }
                summary.append(
                    dict(
                        split=split,
                        cohort=label,
                        mode=mode,
                        n=len(rows),
                        **sums,
                        steps=steps,
                        ms=1000 * sum(r["cpu"] for r in rows) / steps,
                        calls=sum(r["calls"] for r in rows) / steps,
                        max_calls=max(r["max_calls"] for r in rows),
                        max_cpu=max(r["max_cpu"] for r in rows),
                    )
                )
            comparisons = [("k2", "full"), ("k2", "fine"), ("full", "fine")]
            if "resume" in arms:
                comparisons += [
                    ("resume", "latch"),
                    ("resume", "full"),
                    ("k2", "k1"),
                    ("k2", "k3"),
                ]
            for x, y in comparisons:
                pairs = []
                wins = losses = 0
                for a, b in zip(arms[x], arms[y], strict=True):
                    assert (a["seed"], a["task"]) == (b["seed"], b["task"])
                    wins += a["success"] > b["success"]
                    losses += a["success"] < b["success"]
                    vals = [a[k] - b[k] for k in ("success", "unsafe", "timeout", "ret")]
                    vals += [1000 * (a["cpu"] / a["steps"] - b["cpu"] / b["steps"])]
                    pairs.append((a["seed"], vals))
                contrasts.append(
                    dict(
                        split=split,
                        cohort=label,
                        left=x,
                        right=y,
                        n=len(pairs),
                        wins=wins,
                        losses=losses,
                        **intervals(
                            split, pairs, ("success", "unsafe", "timeout", "ret", "ms")
                        ),
                    )
                )
    return summary, contrasts


def effects(rows):
    for split, part in group(rows, "split").items():
        for kind, items in group(part, "kind").items():
            for phase, sub in [("all", items), *group(items, "phase").items()]:
                if phase != "all" and kind != "k2":
                    continue
                sums = {
                    k: sum(r[k] for r in sub)
                    for k in (
                        "q_changed",
                        "best",
                        "disjoint",
                        "command",
                        "better",
                        "worse",
                        "win",
                        "loss",
                        "avoided",
                        "caused",
                        "safe4",
                        "closer",
                        "farther",
                    )
                }
                pairs = [
                    (r["seed"], (r["win"] - r["loss"], r["caused"] - r["avoided"], r["gap"]))
                    for r in sub
                ]
                yield dict(
                    split=split,
                    kind=kind,
                    phase=phase,
                    n=len(sub),
                    seeds=len({r["seed"] for r in sub}),
                    **sums,
                    **intervals(split, pairs, ("success", "unsafe", "ret")),
                )

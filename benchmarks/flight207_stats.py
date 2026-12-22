"""Cluster-paired effects. Each draw keeps all decisions and tasks of a sampled seed."""

import numpy as np

from experiments.flight207 import TEST
from experiments.flight207_run import ARMS
from scenarios.flight203 import TASKS

CONTRASTS = (
    ("full", "off"),
    ("full", "zero"),
    ("full", "fine"),
    ("off", "fine"),
    ("full", "pre_full"),
    ("pre_full", "pre_off"),
    ("pre_full", "pre_zero"),
    ("pre_full", "pre_fine"),
)
PHASES = ("before", "first", "kept", "lost", "regained")
MEASURES = ("success", "unsafe", "timeout", "ret", "progress4", "ms", "per_calls", "steps")
COUNTS = (
    "command",
    "best",
    "q_changed",
    "value_changed",
    "better",
    "worse",
    "win",
    "loss",
    "avoided",
    "caused",
    "safe4",
    "closer",
    "farther",
    "faster",
    "slower",
)


def weights():
    w = np.ones((10001, len(TEST)))
    rng = np.random.default_rng(207)
    for k in (0, 1):
        block = w[:, k::2]
        n = block.shape[1]
        block[1:] = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    return w


def interval(weights, rows, fn):
    first = fn(rows[0])
    sums = np.zeros((len(TEST), len(first)))
    for r in rows:
        sums[r["seed"] - TEST.start] += fn(r)
    return weights @ sums


def ratio(a, b):
    if b[0] == 0:
        return ("", "", "")
    z = a[b > 0] / b[b > 0]
    if len(z) == 1:
        return (z[0], "", "")
    return (z[0], *np.quantile(z[1:], [0.025, 0.975]))


def summaries(rows, w):
    flights = rows["flights"]
    all_seeds = {(r["seed"], r["task"], r["arm"]): r for r in flights}
    assert len(all_seeds) == len(flights) == len(TEST) * len(TASKS) * len(ARMS)
    for key, predicate in [
        ("all", lambda r: True),
        ("miss", lambda r: not r["initial_hit"]),
        ("hit", lambda r: r["initial_hit"]),
        ("far", lambda r: TASKS[r["task"]] >= 3.6),
        ("far_miss", lambda r: not r["initial_hit"] and TASKS[r["task"]] >= 3.6),
        *((t, lambda r, t=t: r["task"] == t) for t in TASKS),
    ]:
        group = {a: [r for r in flights if r["arm"] == a and predicate(r)] for a in ARMS}
        if not group["full"]:
            continue
        for arm, g in group.items():
            n = len(g)
            total = sum(x["steps"] for x in g)
            rows["summary"].append(
                dict(
                    cohort=key,
                    arm=arm,
                    n=n,
                    wins=sum(r["success"] for r in g),
                    failures=sum(r["unsafe"] for r in g),
                    timeouts=sum(r["timeout"] for r in g),
                    decisions=total,
                    avg_calls=sum(r["calls"] for r in g) / total,
                    avg_ms=sum(r["cpu"] for r in g) * 1000 / total,
                    **{k: np.mean([r[k] for r in g]) for k in MEASURES},
                )
            )
        for left, right in CONTRASTS:
            a, b = group[left], group[right]
            records = []
            for x, y in zip(a, b, strict=True):
                assert (x["seed"], x["task"]) == (y["seed"], y["task"])
                records.append(dict(seed=x["seed"], **{k: x[k] - y[k] for k in MEASURES}))
            sums = interval(w, records, lambda r: [1] + [r[k] for k in MEASURES])
            for i, k in enumerate(MEASURES, 1):
                d, lo, h = ratio(sums[:, i], sums[:, 0])
                rows["paired"].append(
                    dict(
                        cohort=key,
                        left=left,
                        right=right,
                        n=len(a),
                        win=sum(r["success"] > 0 for r in records),
                        loss=sum(r["success"] < 0 for r in records),
                        metric=k,
                        difference=d,
                        low=lo,
                        high=h,
                    )
                )


def groups():
    return [
        ("all", lambda r: True),
        ("miss", lambda r: not r["probe_hit"]),
        ("hit", lambda r: r["probe_hit"]),
        ("coarse", lambda r: r["group"] == "coarse"),
        ("exclusive", lambda r: r["strict"]),
        ("neither", lambda r: r["group"] == "neither"),
        ("internal", lambda r: r["group"] == "internal"),
        ("hit_moved", lambda r: r["probe_hit"] and r["coarse_goal"]),
        ("hit_no_move", lambda r: r["probe_hit"] and not r["coarse_goal"]),
        ("coarse_far", lambda r: r["group"] == "coarse" and r["distance"] >= 3.6),
        ("coarse_changed", lambda r: r["group"] == "coarse" and r["command"]),
        ("first_after", lambda r: r["phase"] == "first" and r["step"] > 0),
        ("coarse_before", lambda r: r["group"] == "coarse" and r["phase"] == "before"),
        ("coarse_lost", lambda r: r["group"] == "coarse" and r["phase"] == "lost"),
        *((k, lambda r, k=k: r["phase"] == k) for k in PHASES),
    ]


def effects(rows, w):
    for control in ("off", "zero", "fine"):
        data = [r for r in rows["comparisons"] if r["control"] == control]
        for group, pred in groups():
            g = [r for r in data if pred(r)]
            if not g:
                continue
            entries = dict(
                control=control,
                cohort=group,
                n=len(g),
                seeds=len({r["seed"] for r in g}),
                flights=len({(r["seed"], r["task"]) for r in g}),
                **{k: sum(r[k] for r in g) for k in COUNTS},
            )
            entries["ties"] = len(g) - entries["better"] - entries["worse"]
            entries["success_ties"] = len(g) - entries["win"] - entries["loss"]
            z = interval(
                w,
                g,
                lambda r: [
                    1,
                    r["win"] - r["loss"],
                    r["avoided"] - r["caused"],
                    r["gap"],
                    r["better"],
                    r["better"] + r["worse"],
                    r["closer"],
                    r["closer"] + r["farther"],
                    r["progress_gap"],
                    r["safe4"],
                    r["velocity_gap"],
                    r["command"],
                    r["win"],
                    r["win"] + r["loss"],
                    r["faster"],
                    r["faster"] + r["slower"],
                ],
            )
            for k, top, bot in [
                ("success_delta", 1, 0),
                ("safety_delta", 2, 0),
                ("return_delta", 3, 0),
                ("decisive", 4, 5),
                ("nearer_rate", 6, 7),
                ("progress4_m", 8, 9),
                ("velocity", 10, 0),
                ("changed_rate", 11, 0),
                ("win_rate", 12, 13),
                ("velocity_rate", 14, 15),
            ]:
                d, lo, h = ratio(z[:, top], z[:, bot])
                entries.update({k: d, k + "_lo": lo, k + "_hi": h})
            rows["effects"].append(entries)


def handover(rows, w):
    per = {}
    for r in rows["comparisons"]:
        if r["control"] == "off":
            per.setdefault((r["seed"], r["task"]), []).append(r)
    for (c, t), g in per.items():
        first = next((i for i, r in enumerate(g) if r["phase"] == "first"), None)
        if first is None or not first:
            continue
        prev, hit = g[first - 1], g[first]
        assert prev["phase"] == "before"
        item = dict(
            seed=c,
            task=t,
            step=first,
            lost_later=int(any(r["phase"] == "lost" for r in g)),
            coarse_prev=int(prev["group"] == "coarse"),
            **{
                s + "_" + k: r[k]
                for s, r in (("before", prev), ("hit", hit))
                for k in ("command", "q_changed", "better", "worse", "win", "loss", "gap")
            },
        )
        rows["handover"].append(item)
    g = rows["handover"]
    if g:
        for k in ("command", "q_changed", "better", "worse", "win", "loss", "gap"):
            a, b = "before_" + k, "hit_" + k
            z = interval(w, g, lambda r: [1, r[a], r[b]])
            d, lo, h = ratio(z[:, 2] - z[:, 1], z[:, 0])
            rows["switch"].append(
                dict(
                    metric=k,
                    n=len(g),
                    before=z[0, 1],
                    hit=z[0, 2],
                    lost=sum(r["lost_later"] for r in g),
                    difference=d,
                    low=lo,
                    high=h,
                )
            )


def menus(rows, w, *, one_per_seed=True):
    index = {(r["seed"], r["task"], r["step"], r["arm"]): r for r in rows["actions"]}
    for group in ("coarse", "hit", "neither"):
        group_rows = [r for r in rows["actions"] if r["group"] == group]
        for name in ("full", "off", "fine", "zero"):
            g = [r for r in group_rows if r["arm"] == name]
            if not g:
                continue
            if one_per_seed:
                assert len(g) == len({r["seed"] for r in g})

            def base(r):
                return index[r["seed"], r["task"], r["step"], "full"]

            rec = dict(
                group=group,
                arm=name,
                n=len(g),
                can_succeed=sum(r["can_succeed"] for r in g),
                reached=sum(r["success"] for r in g),
                unsafe=sum(r["unsafe"] for r in g),
                avg_regret=np.mean([r["regret"] for r in g]),
            )
            z = interval(
                w,
                g,
                lambda r: [
                    r["informative"],
                    r["informative"] * r["chosen_best"],
                    r["informative"] * (base(r)["chosen_best"] - r["chosen_best"]),
                    r["distinct17"],
                    r["distinct17"] * r["lead_best"],
                    r["distinct17"] * (base(r)["lead_best"] - r["lead_best"]),
                ],
            )
            for k, j in (("actual", 0), ("top17", 3)):
                rec[k + "_n"] = int(z[0, j])
                rec[k + "_hits"] = int(z[0, j + 1])
                rec[k + "_rate"] = ratio(z[:, j + 1], z[:, j])[0]
                r, lo, h = ratio(z[:, j + 2], z[:, j])
                rec.update({k + "_delta": r, k + "_lo": lo, k + "_hi": h})
            rows["accuracy"].append(rec)
    winds = rows["winds"]
    ref = {(r["seed"], r["task"], r["step"], r["wind"]): r for r in winds if r["arm"] == "full"}
    for k in ("coarse", "hit", "neither"):
        for name in ("off", "zero", "fine"):
            g = [r for r in winds if r["group"] == k and r["arm"] == name]
            if not g:
                continue

            def x(r):
                return ref[r["seed"], r["task"], r["step"], r["wind"]]

            z = interval(
                w, g, lambda r: [1, x(r)["success"] - r["success"], x(r)["ret"] - r["ret"]]
            )
            d, lo, h = ratio(z[:, 1], z[:, 0])
            rows["retest"].append(
                dict(
                    group=k,
                    control=name,
                    n=len(g),
                    states=len(g) // 3,
                    full_success=sum(x(r)["success"] for r in g),
                    other_success=sum(r["success"] for r in g),
                    wins=sum(x(r)["success"] > r["success"] for r in g),
                    losses=sum(x(r)["success"] < r["success"] for r in g),
                    full_unsafe=sum(x(r)["unsafe"] for r in g),
                    other_unsafe=sum(r["unsafe"] for r in g),
                    difference=d,
                    low=lo,
                    high=h,
                    return_delta=z[0, 2] / z[0, 0],
                )
            )

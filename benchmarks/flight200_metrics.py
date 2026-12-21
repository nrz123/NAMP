"""Descriptive effects and paired uncertainty at the seed, flight and decision levels."""

from collections import defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from experiments.flight197 import DISTANCES
from experiments.flight200 import TEST
from experiments.flight200_run import ARMS

STAGES = ("neither", "coarse", "both", "fine")


@lru_cache(maxsize=1)
def resampling():
    # Keep the entire cluster of three distances, times and controls for each seed.
    rng = np.random.default_rng(200)
    return rng.multinomial(len(TEST), np.full(len(TEST), 1 / len(TEST)), size=10000).astype(
        float
    )


def interval(rows, func):
    sums = np.zeros((len(TEST), 2))
    for r in rows:
        sums[r["seed"] - TEST.start] += func(r), 1
    counts = resampling() @ sums
    good = counts[:, 1] > 0
    return np.quantile(counts[good, 0] / counts[good, 1], [0.025, 0.975])


def closed(rows):
    for distance in (*DISTANCES, "all"):
        data = {
            a: [x for x in rows if distance in ("all", x["distance"]) and x["arm"] == a]
            for a in ARMS
        }
        for a, b in (
            ("pre", "pre_off"),
            ("post", "post_off"),
            ("post", "pre"),
            ("post_off", "pre_off"),
        ):
            seq = data[a]
            match = []
            for x, y in zip(seq, data[b], strict=True):
                assert (x["seed"], x["distance"]) == (y["seed"], y["distance"])
                match.append(dict(seed=x["seed"], delta=x["success"] - y["success"]))
            for rec, x, y in zip(match, seq, data[b], strict=True):
                rec["safety"] = x["unsafe"] - y["unsafe"]
            safety_ci = interval(match, lambda r: r["safety"])
            win = sum(r["delta"] == 1 for r in match)
            loss = sum(r["delta"] == -1 for r in match)
            lo, hi = interval(match, lambda r: r["delta"])
            p = binomtest(win, win + loss).pvalue if win + loss else 1.0
            steps = sum(x["steps"] for x in seq)
            yield dict(
                distance=distance,
                arm=a,
                reference=b,
                n=len(seq),
                steps=steps,
                **{
                    m: sum(r[m] for r in seq)
                    for m in (
                        "success",
                        "unsafe",
                        "fine",
                        "moved",
                        "extra",
                        "strict",
                        "blocked",
                    )
                },
                ref_success=sum(r["success"] for r in data[b]),
                ref_unsafe=sum(r["unsafe"] for r in data[b]),
                avoided=sum(r["safety"] == -1 for r in match),
                added=sum(r["safety"] == 1 for r in match),
                unsafe_lo=safety_ci[0],
                unsafe_hi=safety_ci[1],
                win=win,
                loss=loss,
                delta=(win - loss) / len(seq),
                lo=lo,
                hi=hi,
                p=p if distance != "all" else "",
                calls=sum(r["calls"] for r in seq) / steps,
                cpu_ms=1000 * sum(r["cpu"] for r in seq) / steps,
                ref_calls=sum(r["calls"] for r in data[b]) / sum(r["steps"] for r in data[b]),
                ref_cpu_ms=1000
                * sum(r["cpu"] for r in data[b])
                / sum(r["steps"] for r in data[b]),
            )


def summarize(rows, prefix=""):
    short = [r[prefix + "short"] for r in rows if r[prefix + "short"] != ""]
    short_ci = (
        interval([r for r in rows if r[prefix + "short"] != ""], lambda r: r[prefix + "short"])
        if short
        else ("", "")
    )
    diffs = [r[prefix + "gap"] for r in rows]
    changes = sum(r[prefix + "change"] for r in rows)
    won = sum(r[prefix + "better"] for r in rows)
    lost = sum(r[prefix + "worse"] for r in rows)
    gain = sum(r[prefix + "win"] for r in rows)
    cost = sum(r[prefix + "loss"] for r in rows)
    low, high = interval(rows, lambda r: r[prefix + "win"] - r[prefix + "loss"])
    gl, gh = interval(rows, lambda r: r[prefix + "gap"])
    return dict(
        n=len(rows),
        seeds=len({r["seed"] for r in rows}),
        flights=len({(r["seed"], r["distance"]) for r in rows}),
        changed=changes,
        rate=changes / len(rows),
        l2=mean(r[prefix + "distance_action"] for r in rows),
        top_changed=sum(r[prefix + "best_change"] for r in rows),
        q_changed=sum(r[prefix + "dq"] > 1e-9 for r in rows),
        value_up=sum(r[prefix + "dv"] > 1e-9 for r in rows),
        better=won,
        worse=lost,
        tie=len(rows) - won - lost,
        accuracy=won / (won + lost) if won + lost else "",
        return_gain=mean(diffs),
        return_lo=gl,
        return_hi=gh,
        wins=gain,
        losses=cost,
        success_delta=(gain - cost) / len(rows),
        lo=low,
        hi=high,
        success=sum(r["result"] == 1 for r in rows),
        alt_success=sum(r[prefix + "event"] == 1 for r in rows),
        short_n=len(short),
        closer=sum(z > 1e-9 for z in short),
        farther=sum(z < -1e-9 for z in short),
        gain_m=mean(short) if short else "",
        gain_m_lo=short_ci[0],
        gain_m_hi=short_ci[1],
        within=sum(r["within"] == 1 for r in rows),
        nominal=sum(r["within"] == r["nominal"] == 1 for r in rows),
        wind=sum(r["within"] == r["wind"] == 1 for r in rows),
        exact=sum(r["exact_wind"] == 1 for r in rows),
    )


def effects(rows):
    # Group membership is assigned from the original full planner before any change.
    for arm in ("pre", "post"):
        x = [r for r in rows if r["arm"] == arm]
        slices = defaultdict(list)
        for r in x:
            for field in ("stage", "inclusive", "first_stage", "distance", "band"):
                slices[field, str(r[field])].append(r)
            slices["all", "all"].append(r)
            slices["fine_reached", str(r["fine"])].append(r)
            slices["root_failure", str(r["root_fail"])].append(r)
            slices["root_positive", str(r["root_goal"])].append(r)
            slices["by_task", str(r["distance"]) + "_" + r["stage"]].append(r)
            slices["by_gap", r["band"] + "_" + r["stage"]].append(r)
            slices["root_by_stage", str(r["root_fail"]) + "_" + r["stage"]].append(r)
            if r["fine"] and r["off_fine"]:
                slices["fine_repeated", r["stage"]].append(r)
            if r["step"] == 1:
                slices["initial_task", str(r["distance"]) + "_" + r["stage"]].append(r)
                slices["initial", r["stage"]].append(r)
            if r["fine_physical"]:
                slices["fine_checked", "fine_and_candidate"].append(r)
            if r["strict"]:
                slices["exclusive", "strict"].append(r)
            if r["clean"]:
                slices["exclusive", "clean"].append(r)
            if r["stage"] == "coarse" and r["short"] != "" and r["gap_m"] > 2.4:
                label = (
                    "closer"
                    if r["short"] > 1e-9
                    else "farther"
                    if r["short"] < -1e-9
                    else "tie"
                )
                slices["far_direction", label].append(r)
            if r["coarse"]:
                if r["stage"] == "coarse" and r["within"]:
                    slices[
                        "by_task_wind", str(r["distance"]) + ("_hit" if r["wind"] else "_miss")
                    ].append(r)
                slices["endpoint", r["stage"] + "_" + str(r["endpoint_code"])].append(r)
                for metric in ("nominal", "wind"):
                    status = "late" if not r["within"] else "hit" if r[metric] else "miss"
                    slices[metric, r["stage"] + "_" + status].append(r)
                if r["within"]:
                    slices["within", r["stage"]].append(r)
                if (
                    r["stage"] == "coarse"
                    and r["within"]
                    and not r["nominal"]
                    and not r["wind"]
                ):
                    slices["both_missed", "coarse"].append(r)
        for (attr, level), seq in slices.items():
            for kind, prefix in (("off", ""), ("zero", "pos_")):
                if prefix and not all(s["coarse"] for s in seq):
                    continue
                yield dict(
                    arm=arm, control=kind, split=attr, level=level, **summarize(seq, prefix)
                )


def transitions(rows):
    """First fine contact after a prior miss; separate coarse-only to fine transitions."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["arm"], r["seed"], r["distance"]].append(r)
    for (arm, seed, distance), seq in grouped.items():
        assert [x["step"] for x in seq] == list(range(1, len(seq) + 1))
        first = next((i for i, x in enumerate(seq) if x["fine"]), None)
        visits = [i for i, r in enumerate(seq) if r["stage"] == "coarse"]
        if first is not None and first > 0:
            yield link(seq, first - 1, first, "first_contact")
            prior = [i for i in visits if i < first]
            if prior:
                yield link(seq, prior[-1], first, "last_coarse")
        if visits:
            after = next((i for i in range(visits[0] + 1, len(seq)) if seq[i]["fine"]), None)
            if after is not None:
                yield link(seq, visits[0], after, "next_fine")
        adjacent = next(
            (i for i in visits if i + 1 < len(seq) and seq[i + 1]["stage"] == "both"), None
        )
        if adjacent is not None:
            yield link(seq, adjacent, adjacent + 1, "adjacent_both")
        for pair, kind in (
            (("both", "coarse"), "reverse"),
            (("coarse", "coarse"), "stay_coarse"),
            (("both", "both"), "stay_both"),
        ):
            j = next(
                (
                    i
                    for i in range(len(seq) - 1)
                    if (seq[i]["stage"], seq[i + 1]["stage"]) == pair
                ),
                None,
            )
            if j is not None:
                yield link(seq, j, j + 1, kind)


def link(seq, i, j, kind):
    a, b = seq[i], seq[j]
    return dict(
        arm=a["arm"],
        seed=a["seed"],
        distance=a["distance"],
        kind=kind,
        step=a["step"],
        contact=b["step"],
        before=a["stage"],
        after=b["stage"],
        before_m=a["gap_m"],
        after_m=b["gap_m"],
        remaining_after=len(seq) - j - 1,
        lost_again=int(any(not s["fine"] for s in seq[j + 1 :])),
        result=b["result"],
        **{
            k + "_" + label: s.get(k, "")
            for label, s in (("before", a), ("after", b))
            for k in (
                "change",
                "distance_action",
                "gap",
                "pos_change",
                "pos_distance_action",
                "pos_gap",
                "fine_change",
                "fine_distance_action",
            )
        },
    )


def takeover(links):
    groups = defaultdict(list)
    for r in links:
        for d in (r["distance"], "all"):
            groups[r["arm"], d, r["kind"]].append(r)
    for (arm, d, kind), seq in groups.items():
        for key in ("change", "pos_change", "fine_change"):
            p = key.removesuffix("change")
            x = [r for r in seq if r[key + "_before"] != "" and r[key + "_after"] != ""]
            if not x:
                continue

            def change(r):
                return r[key + "_after"] - r[key + "_before"]

            lo, hi = interval(x, change)
            yield dict(
                arm=arm,
                distance=d,
                kind=kind,
                control={"": "off", "pos_": "zero", "fine_": "fine_off"}[p],
                n=len(x),
                seeds=len({r["seed"] for r in x}),
                before=sum(r[key + "_before"] for r in x),
                after=sum(r[key + "_after"] for r in x),
                reduced=sum(change(r) < 0 for r in x),
                increased=sum(change(r) > 0 for r in x),
                delta=mean(change(r) for r in x),
                lo=lo,
                hi=hi,
                **{k: mean(r[k] for r in x) for k in ("before_m", "after_m")},
                l2_before=mean(r[p + "distance_action_before"] for r in x),
                l2_after=mean(r[p + "distance_action_after"] for r in x),
                next_observed=sum(r["remaining_after"] > 0 for r in x),
                lost_again=sum(r["lost_again"] for r in x),
            )


def menus(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["subset"]].append(r)
        if r["stage"] == "coarse":
            groups["late" if not r["within"] else "hit" if r["wind"] else "miss"].append(r)
            if r["step"] == 1 and r["distance"] == 3.6:
                groups["far_start"].append(r)
            if r["gap_m"] > 2.4:
                groups["far_now"].append(r)
            if r["strict"]:
                groups["strict"].append(r)
    for subset, seq in groups.items():
        use = [r for r in seq if r["informative"]]
        lo, hi = interval(use, lambda r: r["top"] - r["off_top"]) if use else ("", "")
        yield dict(
            subset=subset,
            n=len(seq),
            seeds=len({r["seed"] for r in seq}),
            informative=len(use),
            top=sum(r["top"] for r in use),
            off_top=sum(r["off_top"] for r in use),
            q_top=sum(r["top_q"] for r in use),
            top_lo=lo,
            top_hi=hi,
            repeat_full=sum(r["repeat_full"] == 1 for r in seq if r["gain_off"] != ""),
            repeat_off=sum(r["repeat_off"] == 1 for r in seq if r["gain_off"] != ""),
            repeat_zero=sum(r["repeat_zero"] == 1 for r in seq if r["gain_off"] != ""),
            possible=sum(r["success_possible"] for r in use),
            regret=mean(r["regret"] for r in seq),
            off_regret=mean(r["off_regret"] for r in seq),
            repeat_wins=sum(r["gain_off"] != "" and r["gain_off"] > 1e-10 for r in seq),
            repeat_losses=sum(r["gain_off"] != "" and r["gain_off"] < -1e-10 for r in seq),
            repeat_positive_wins=sum(
                r["gain_zero"] != "" and r["gain_zero"] > 1e-10 for r in seq
            ),
            repeat_positive_losses=sum(
                r["gain_zero"] != "" and r["gain_zero"] < -1e-10 for r in seq
            ),
        )


def sensitivity(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["arm"] != "post":
            continue
        for label in (
            r["stage"],
            "all",
            "fine_" + str(r["fine"]),
            "gap_" + r["band"],
            r["band"] + "_" + r["stage"],
        ):
            groups[label].append(r)
    for label, seq in groups.items():
        yield dict(
            subset=label,
            n=len(seq),
            off=sum(r["change"] for r in seq),
            fine_off=sum(r["fine_change"] for r in seq),
            only_coarse=sum(r["change"] > r["fine_change"] for r in seq),
            only_fine=sum(r["change"] < r["fine_change"] for r in seq),
            both=sum(r["change"] and r["fine_change"] for r in seq),
            neither=sum(not (r["change"] or r["fine_change"]) for r in seq),
            off_l2=mean(r["distance_action"] for r in seq),
            fine_l2=mean(r["fine_distance_action"] for r in seq),
        )

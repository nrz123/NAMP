"""R160。汇总历史更新和新配对。一个状态的同一位置只计一对，不把扰动当独立状态。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from benchmarks.flight_trials import verify_csv
from benchmarks.timing_data import historical, load, weight
from experiments.ranking import CFG, TASKS
from experiments.timing_trials import ARCHIVE, PHASES

COMMON = ("I1L1", "I2L1", "I2L2", "I2L3", "I3L1")


def groups(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return out


def confidence(a, b, threshold):
    """两条扰动序列分别超过阈值。符号相反与一边接近平局分列。"""
    if min(abs(a), abs(b)) <= threshold:
        return "weak"
    return "same" if a * b > 0 else "flip"


def pair_metrics(data):
    a, b = [d["gap"] for d in data]
    x, y = [d["first"] for d in data]
    assert (x == 1) == (y == 1)
    net = (a + b) / 2
    safe = [r["safe"] - r["other_safe"] for r in data]
    return dict(
        gap_a=a,
        gap_b=b,
        signed=net,
        impact=abs(net),
        absolute=(abs(a) + abs(b)) / 2,
        full=abs(mean(d["full"] for d in data)),
        h4=abs(mean(d["d4"] for d in data)),
        h8=abs(mean(d["d8"] for d in data)),
        usable=sum(abs(v) > CFG.rank_min for v in (a, b)),
        both=confidence(a, b, CFG.rank_min),
        label=confidence(a, b, CFG.rank_scale),
        large=confidence(a, b, 0.01),
        first_a=x,
        first_b=y,
        delay="now" if x == 1 else ("later" if x or y else "never"),
        changed=int(any(safe)),
        safe_delta=mean(safe),
        supports=int(net > CFG.rank_min),
        opposes=int(net < -CFG.rank_min),
    )


def records(row, comparisons):
    t, c, p = row["task"], row["case"], row["phase"]
    x, y, _ = row["state"]
    bounds = TASKS[t][0].bounds
    ratio = max(abs(x) / bounds[0], abs(y) / bounds[1])
    band = "low" if ratio < 0.5 else ("mid" if ratio < 0.8 else "high")
    key = dict(
        task=t,
        case=c,
        stream=row["stream"],
        phase=p,
        step=row["step"],
        state=f"{t}-{c}-{p}",
        band=band,
    )
    pairs = []
    for r, m in comparisons:
        i, j = r["iteration"], r["level"]
        slot = f"I{i}L{j}" if i <= 3 else "extra_last"
        assert slot in COMMON or (j == 1 and i == len(row["counts"]))
        pairs.append(
            dict(
                **key,
                slot=slot,
                iteration=i,
                level=j,
                entries=r["entries"],
                picked=tuple(r["picked"]),
                alternate=tuple(r["alternate"]),
                **pair_metrics(m),
            )
        )
    traces = row.get("base", []) + [v for r, _ in comparisons for v in r["paths"]]
    state = dict(
        **key,
        x=x,
        y=y,
        ratio=ratio,
        prefix=len(row["prefix"]),
        reached=int("base" in row),
        rounds=len(row.get("counts", [])),
        traces=len(traces),
        steps=sum(len(v["actions"]) for v in traces),
        pairs=len(pairs),
        any_change=int(any(q["changed"] for q in pairs)),
        any_stable=int(any(q["label"] == "same" for q in pairs)),
        peak=max((q["impact"] for q in pairs), default=None),
    )
    return state, pairs


def summarize(rows):
    return dict(
        states=len({x["state"] for x in rows}),
        pairs=len(rows),
        usable=sum(x["usable"] for x in rows),
        comparable=sum(x["both"] != "weak" for x in rows),
        flips=sum(x["both"] == "flip" for x in rows),
        same=sum(x["label"] == "same" for x in rows),
        large=sum(x["large"] == "same" for x in rows),
        now=sum(x["delay"] == "now" for x in rows),
        later=sum(x["delay"] == "later" for x in rows),
        safety=sum(x["changed"] for x in rows),
        win=sum(x["supports"] for x in rows),
        lose=sum(x["opposes"] for x in rows),
        median=median(x["impact"] for x in rows),
        **{
            k: mean(x[k] for x in rows)
            for k in ("impact", "absolute", "signed", "h4", "h8", "full", "safe_delta")
        },
    )


def aggregate(pairs):
    # 跨时刻、任务和风险带只用固定五个位置。末次追加迭代取决于原算法。
    fixed = [r for r in pairs if r["slot"] in COMMON]
    yield dict(axis="all", name="all", **summarize(pairs))
    for k in ("slot", "delay", "phase", "band", "task", "stream"):
        for name, rows in groups(pairs if k in ("slot", "delay") else fixed, k).items():
            yield dict(axis=k, name=name, **summarize(rows))
    for label, rows in groups(fixed, "slot").items():
        for band, sub in groups(rows, "band").items():
            yield dict(axis="band_slot", name=band + "_" + label, **summarize(sub))
    for p, rows in groups(pairs, "phase").items():
        for label, subset in groups(rows, "slot").items():
            yield dict(axis="phase_slot", name=p + "_" + label, **summarize(subset))


def matched(pairs):
    """相同前缀比较迭代与层级。时机比较仅限三个时刻均到达的同一起点和位置。"""
    contrasts = [
        ("I1L1", "I2L1"),
        ("I1L1", "I3L1"),
        ("I2L1", "I3L1"),
        ("I3L1", "extra_last"),
        ("I2L1", "I2L2"),
        ("I2L1", "I2L3"),
        ("I2L2", "I2L3"),
    ]
    blocks = defaultdict(dict)
    for r in pairs:
        blocks[r["state"]][r["slot"]] = r
    for a, b in contrasts:
        common = [(v[a], v[b]) for v in blocks.values() if a in v and b in v]
        yield from differences(a, b, common)
        # 额外限制首选和备选的格长指数增量都相同，以检验方向组合构成的影响。
        exact = [
            (x, y)
            for x, y in common
            if x["picked"] == y["picked"] and x["alternate"] == y["alternate"]
        ]
        yield from differences(a, b, exact, match="same_increments")
    times = defaultdict(dict)
    for r in pairs:
        if r["slot"] in COMMON:
            times[r["task"], r["case"], r["slot"]][r["phase"]] = r
    for a, b in (("early", "middle"), ("middle", "late"), ("early", "late")):
        yield from differences(
            a, b, [(v[a], v[b]) for v in times.values() if len(v) == len(PHASES)]
        )


def differences(a, b, rows, match="all"):
    """分别去掉一个种子或一项任务，检查差异是否依赖单个组。"""
    if not rows:
        return
    cases = {x["case"] for x, _ in rows}
    for metric in ("impact", "h8", "safe_delta", "signed", "stable"):

        def value(r):
            return int(r["label"] == "same") if metric == "stable" else r[metric]

        diff = [value(x) - value(y) for x, y in rows]

        def leave_out(field):
            keys = [x[field] for x, _ in rows]
            if len(set(keys)) < 2:
                return None, None
            means = [
                mean(d for tag, d in zip(keys, diff, strict=True) if tag != key)
                for key in set(keys)
            ]
            return min(means), max(means)

        lo, hi = leave_out("case")
        task_lo, task_hi = leave_out("task")
        yield dict(
            a=a,
            b=b,
            metric=metric,
            match=match,
            n=len(rows),
            seeds=len(cases),
            left=mean(value(x) for x, _ in rows),
            right=mean(value(y) for _, y in rows),
            delta=mean(diff),
            min_loo=lo,
            max_loo=hi,
            min_no_task=task_lo,
            max_no_task=task_hi,
        )


def horizon_check(observations):
    """以原多时距标签为参照，检查只看前 4 步、前 8 步或全程时会漏掉哪些反馈。"""
    for phase in ("all", *PHASES):
        use = [m for p, m in observations if phase in ("all", p)]
        active = [m for m in use if abs(m["gap"]) > CFG.rank_min]
        for field in ("d4", "d8", "full"):
            seen = [m for m in active if abs(m[field]) > CFG.rank_min]
            yield dict(
                phase=phase,
                field=field,
                n=len(use),
                active=len(active),
                missed=len(active) - len(seen),
                flipped=sum(m[field] * m["gap"] < 0 for m in seen),
                immediate=sum(m["first"] == 1 for m in active),
                lag2_4=sum(2 <= m["first"] <= 4 for m in active),
                lag5_8=sum(5 <= m["first"] <= 8 for m in active),
                lag9_plus=sum(m["first"] > 8 for m in active),
            )


def transfer(rows):
    """以一次轨迹给出标签，另一次独立检验。同一对交换两次角色，不能当独立样本。"""
    for threshold in (CFG.rank_min, CFG.rank_scale, 0.01):
        tested = []
        for r in rows:
            a, b = r["gap_a"], r["gap_b"]
            for x, y in ((a, b), (b, a)):
                if abs(x) > threshold:
                    tested.append((weight(x, r["entries"]), y if x > 0 else -y))
        if not tested:
            continue
        yield dict(
            threshold=threshold,
            n=len(tested),
            confirmed=sum(d > CFG.rank_min for _, d in tested),
            reversed=sum(d < -CFG.rank_min for _, d in tested),
            tied=sum(abs(d) <= CFG.rank_min for _, d in tested),
            total_weight=sum(w for w, _ in tested),
            reversed_weight=sum(w for w, d in tested if d < -CFG.rank_min),
            gain=mean(d for _, d in tested),
            loss=mean(max(-d, 0.0) for _, d in tested),
        )


def history_summary(rows):
    for k in ("iteration", "level", "third", "task"):
        for name, batch in sorted(groups(rows, k).items()):
            yield dict(
                axis=k,
                name=name,
                n=len(batch),
                updates=sum(r["weight"] > 0 for r in batch),
                weight=sum(r["weight"] for r in batch),
                impact=mean(abs(r["gap"]) for r in batch),
                signed=mean(r["gap"] for r in batch),
                changed=sum(r["safe"] != r["other_safe"] for r in batch),
            )


def audit(folder, source=None):
    states, pairs, observations = [], [], []
    for row, items in load(folder, source):
        state, batch = records(row, items)
        states.append(state)
        pairs.extend(batch)
        observations.extend((row["phase"], m) for _, data in items for m in data)
    history = list(historical())
    tables = dict(
        states=states,
        pairs=pairs,
        summary=list(aggregate(pairs)),
        matched=list(matched(pairs)),
        training=history,
        history=list(history_summary(history)),
        transfer=list(transfer(pairs)),
        horizons=list(horizon_check(observations)),
    )
    for key, rows in tables.items():
        for r in rows:
            for field, value in r.items():
                if isinstance(value, float):
                    r[field] = round(value, 10)
        verify_csv(folder, key, rows, bool(source))
        print(key, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

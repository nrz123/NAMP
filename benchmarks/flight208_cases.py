"""R208. 从每轮保存的坐标复查停止层，再用真实风扰重放闭环和单动作分支。"""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight201_cases import audit_passes
from benchmarks.flight207_cases import check_request, effect, outcome, replay, stage
from experiments.flight197_run import flags
from experiments.flight208_probe import eligible
from experiments.flight208_run import PRIMARY
from experiments.hover181 import stream
from scenarios.flight203 import Flight


def differences(points):
    """比较同一最细坐标系内的位置、姿态、线速度和角速度。"""
    return tuple(len({x[j : j + 3] for x in points}) > 1 for j in (0, 3, 6, 9))


def gate_counts(log, mode):
    counts = Counter()
    ever = False
    for r in log:
        check_request(r)
        counts["stopped_steps"] += r["stops"] > 0
        if mode in PRIMARY + ("k1", "k3"):
            audit_passes(r, "fixed" if mode == "full" else mode)
        n = 0
        streak = 0
        for path, part, hits in zip(r["paths"], r["contacts"], r["hits"], strict=True):
            assert len(part) == len(hits) == 1 + len(path)
            assert all((x[0] > 0) == bool(h) for x, h in zip(part, hits, strict=True))
            mass = part[0][0]
            counts["passes"] += 1
            counts["expansions"] += len(path)
            counts["fine_hits"] += mass > 0
            counts["fractional"] += 0 < mass < 1
            if mode in ("resume", "latch", "streak", "prob"):
                if ever and mass == 0:
                    counts["lost_passes"] += 1
                    counts["restarted"] += bool(path)
                ever |= mass > 0
                streak = streak + 1 if mass else 0
                stop = {
                    "resume": mass > 0,
                    "latch": ever,
                    "prob": mass >= 0.5,
                    "streak": streak >= 2,
                }[mode]
                assert len(path) == (0 if stop else 3)
                n += int(stop)
            if mode == "k2" and len(path) < 3:
                points = {tuple(x) for layer in hits for x in layer}
                assert len(points) >= 2
                changes = differences(points)
                counts["same_xyz"] += not changes[0]
                counts["diff_pose"] += changes[1]
                counts["diff_velocity"] += changes[2]
                counts["diff_spin"] += changes[3]
                counts["only_velocity"] += changes == (False, False, True, False)
                counts["stop_root"] += part[-1][1]
                counts[f"after{len(path)}"] += 1
                counts["fine_absent"] += not hits[0]
        if mode in ("resume", "latch", "streak", "prob"):
            assert n == r["stops"] == r["fine_stops"]
        assert r["credits"] == sum(map(len, r["paths"]))
        counts["stops"] += r["stops"]
    return {
        k: counts[k]
        for k in (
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


def episode(split, c, t, mode, f, keys, hit):
    assert (f["seed"], f["task"], f["mode"], f["digest"]) == (c, t, mode, keys[stream(c)])
    e = Flight(c, t)
    states = [e.s.copy()]
    log = f["log"]
    counts = gate_counts(log, mode)
    for r in log:
        assert e.steps < e.limit and not e.event(e.s)
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
        states.append(e.s.copy())
    assert e.event(e.s) == f["event"] and (f["event"] or e.steps == e.limit)
    return dict(
        split=split,
        seed=c,
        task=t,
        mode=mode,
        hit=int(hit),
        distance=e.distance,
        success=int(f["event"] == 1),
        unsafe=int(f["event"] == -1),
        timeout=int(f["event"] == 0),
        steps=e.steps,
        ret=f["event"] * e.gamma**e.steps,
        **counts,
        calls=sum(r["calls"] for r in log),
        cpu=sum(r["cpu"] for r in log),
        max_calls=max(r["calls"] for r in log),
        max_cpu=max(r["cpu"] for r in log),
    ), states


def top_set(q):
    # 所有与最高分相差不超过 1e-9 的动作一起保留，避免把平票次序变化算作确定反转。
    return set(np.flatnonzero(np.asarray(q) >= max(q) - 1e-9))


def compare(split, c, t, bank, states):
    e = Flight(c, t)
    f = bank["full"]
    seen = last = lost = False
    audits = []
    bills = []
    signals = []
    same = True
    for i, r in enumerate(f["log"]):
        probe = r["probe"]
        bills.append((probe["calls"], probe["cpu"]))
        hit = probe["hit"]
        if not i:
            assert hit == flags(bank["fine"]["log"][0])["fine"]
        phase = stage(hit, seen, last)
        want = set()
        if eligible(r):
            want.add("k2")
        if i and not seen and hit:
            want.add("first")
        if seen and not hit and not lost:
            want.add("loss")
            lost = True
        assert set(probe["trials"]) == want
        full = outcome(e, i, states[i:], f["event"])
        meta = dict(split=split, seed=c, task=t, step=i, phase=phase)
        marks = flags(r)
        signals.append(
            dict(
                **meta,
                hit=int(hit),
                coarse_only=int(not hit and marks["extra"]),
                distance=float(np.linalg.norm(e.goal - states[i][:3])),
                eligible=int("k2" in want),
            )
        )
        for kind, x in probe["trials"].items():
            alt = x["plan"]
            check_request(alt)
            audit_passes(alt, "k2" if kind == "k2" else "fine")
            if kind == "k2":
                assert alt["stops"] > 0
                bills.append((alt["calls"], alt["cpu"]))
            else:
                assert (alt["cpu"], alt["calls"]) == (probe["cpu"], probe["calls"])
                assert flags(alt)["fine"] == hit
            if x["branch"] is None:
                assert alt["action"] == r["action"]
                other = full
            else:
                assert alt["action"] != r["action"]
                other = replay(e, states[i], i, alt["action"], x["branch"], bills)
            # All signed effects below use the substitute minus the full policy.
            delta = effect(alt, r, other, full)
            delta = {k: v for k, v in delta.items() if not k.startswith(("full_", "other_"))}
            audits.append(
                dict(
                    **meta,
                    kind=kind,
                    same_position=int(
                        kind == "k2"
                        and all(
                            len({tuple(x[:3]) for level in row for x in level}) == 1
                            for row in alt["hits"]
                            if len(row) < 4
                        )
                    ),
                    disjoint=int(top_set(r["q"]).isdisjoint(top_set(alt["q"]))),
                    ref_event=full["event"],
                    alt_event=other["event"],
                    **delta,
                )
            )
        if same:
            k2 = bank["k2"]["log"][i]
            prop = probe["trials"]["k2"]["plan"] if "k2" in want else r
            for field in ("v", "q", "action", "calls", "paths", "contacts", "hits"):
                assert k2[field] == prop[field]
            # After the first stop the value stores can differ even if the action is equal.
            same = "k2" not in want
        last = hit
        seen |= hit
    for n, sec in bills:
        costs(n, sec)
    bill = dict(
        split=split,
        seed=c,
        task=t,
        decisions=len(bills),
        calls=sum(x[0] for x in bills),
        cpu=sum(x[1] for x in bills),
        max_calls=max(x[0] for x in bills),
        max_cpu=max(x[1] for x in bills),
    )
    return audits, signals, bill

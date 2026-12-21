"""只读 R173 的根排序、分支证据与同初态分叉，不向规划器传入精确表。"""

import numpy as np

from experiments.gate173 import ARMS, CAP, base, checked, confidence, picks, rank

from .horizon_paths import CODES, ENV, advance
from .reselect_paths import check_item
from .return_trace import loss, optimal


def check_log(log, s, late, active):
    rows, items, ch = log["rows"], log["items"], log["choices"]
    assert set(ch) == set(ARMS if active else "A")
    assert tuple(r["cmd"] for r in rows[:5]) == CODES
    assert 0 < log["base"] <= CAP
    for r in rows:
        assert r["cmd"] == base.command(r["action"])
        assert abs(r["fail"] + r["closed"] + r["u"] - 1) < 1e-9
        assert np.isfinite([r["A"], r["q"], r["u"], r["depth"]]).all()
        h = min(base.CFG.depth, ENV.limit - s[2])
        assert r["priority"] == base.rules(r["q"], r["A"], r["depth"], r["u"], h)["priority"]
        assert bool(r["tail"]) == (r["u"] > 0)
        if r["tail"]:
            assert r["tail"]["seq"][0] == r["cmd"] and 0 < r["tail"]["mass"] <= r["u"] + 1e-10
    assert [z["index"] for z in items] == (picks(rows) if active else [])
    room = CAP - log["base"]
    for z in items:
        check_item(s, rows[z["index"]], z, room, late)
        room -= z["cost"]
    done = checked(rows, items)
    n = len(done)
    for a, i in ch.items():
        v = rank(rows, items, a)
        assert np.isfinite(v[i])
        if v[i] < max(v):
            assert max(v) <= 0 and max(v) - v[i] <= base.CFG.escape_regret + 1e-10
        # 按每个候选的物理档及前缀逐个独立复算修正。
        for j, r in enumerate(rows):
            expected = r["A"]
            if a in "CD" and n == 2 and r["cmd"] not in done:
                assert v[j] == -np.inf
                continue
            for z in items:
                b = rows[z["index"]]
                if (b["cmd"], b["tail"]) != (r["cmd"], r["tail"]) or z["status"] == "limit":
                    continue
                if a == "A" or (a == "D" and n < 2):
                    continue
                w = 1.0
                if a == "E":
                    obs = [np.sign(p["score"]) for p in z["plans"]]
                    if z["status"] == "failed":
                        obs.append(-1)
                    if z["status"] == "end":
                        w = 0.0
                    else:
                        w = (n / 2) * obs.count(obs[-1]) / len(obs)
                    assert abs(confidence(z, n) - w) < 1e-12
                expected += w * z["delta"]
            assert abs(v[j] - expected) < 1e-12
    if active:
        if n < 2:
            assert ch["C"] == ch["B"] and ch["D"] == ch["A"]
        else:
            assert ch["C"] == ch["D"] and rows[ch["C"]]["cmd"] in done
        if n == 0:
            assert len(set(ch.values())) == 1
    return n


def measure(log, a, ref, late):
    rows = log["rows"]
    ch = log["choices"]
    i = ch[a]
    items = log["items"] if a != "A" else []
    v = rank(rows, items, a)
    cmd = rows[i]["cmd"]
    j = CODES.index(cmd)
    j0 = CODES.index(rows[ch["A"]]["cmd"])
    err = rows[i]["q"] + v[i] - rows[i]["A"] - ref[j]
    done = checked(rows, items)
    old = optimal(ref, j0)
    hit = optimal(ref, j)
    return dict(
        cmd=cmd,
        hit=hit,
        regret=loss(ref, j),
        safe=int(late[j] is None),
        outside=int(cmd not in done),
        coverage=int(any(optimal(ref, CODES.index(c)) for c in done)),
        switch=int(j != j0),
        harmed=int(old and not hit),
        saved=int(not old and hit),
        over=max(err, 0.0),
        mae=abs(err),
        bias=err,
        paid=log["base"] + sum(z["cost"] for z in items),
        override=int(v[i] < max(v) - 1e-10),
    )


def probes(log, ref):
    rows = log["rows"]
    n = len(checked(rows, log["items"]))
    for pos, z in enumerate(log["items"], 1):
        row = rows[z["index"]]
        j = CODES.index(row["cmd"])
        w = confidence(z, n)
        err = row["q"] - ref[j]
        yield dict(
            position=pos,
            cmd=row["cmd"],
            status=z["status"],
            count=n,
            cost=z["cost"],
            weight=w,
            delta=z["delta"],
            best=optimal(ref, j),
            raw=err,
            full=err + z["delta"],
            weighted=err + w * z["delta"],
        )


def safe_alternative(s, tape, legal, ref):
    """以已实现冲击事后构造见证，不用于选择。"""
    path = []
    while s[2] < ENV.limit:
        a = max(legal[s], key=lambda cmd: ref[s][CODES.index(cmd)])
        path.append(a)
        s = advance(s, a, tape[s[2]])
        assert not ENV.event(s)
    return path


def first_change(x, y, q, late, legal):
    """共同前缀上首次实际调档量分叉。连续拟合同档但动作不同会影响后续证据，单独记录。"""
    env = base.Meter(x["case"])
    same = True
    for t, (left, right, left_log, right_log) in enumerate(
        zip(x["steps"], y["steps"], x["logs"], y["logs"], strict=False), 1
    ):
        if same:
            assert (
                left_log["base"] == right_log["base"]
                and left_log["rows"] == right_log["rows"]
                and left["paths"] == right["paths"]
            )
            if len(left_log["choices"]) > 1 and len(right_log["choices"]) > 1:
                assert (
                    left_log["items"] == right_log["items"]
                    and left_log["choices"] == right_log["choices"]
                )
        s = tuple(map(int, env.s))
        a, b = base.command(left["action"]), base.command(right["action"])
        if a != b:
            i, j = CODES.index(a), CODES.index(b)
            return dict(
                step=t,
                same_history=int(same),
                x=s[0],
                y=s[1],
                left=a,
                right=b,
                count=len(checked(left_log["rows"], left_log["items"])),
                gain=q[s][i] - q[s][j],
                nominal_left=int(late[s][i] is None),
                nominal_right=int(late[s][j] is None),
                tape_left=int(a in legal.get(s, ())),
                tape_right=int(b in legal.get(s, ())),
            )
        same = same and left["action"] == right["action"]
        assert left["state"] == right["state"]
        env.step(left["action"])
    assert len(x["steps"]) == len(y["steps"])
    return dict.fromkeys(
        (
            "step",
            "same_history",
            "x",
            "y",
            "left",
            "right",
            "count",
            "gain",
            "nominal_left",
            "nominal_right",
            "tape_left",
            "tape_right",
        )
    )

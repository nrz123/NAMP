"""独立重放每次预算分配和共同层提交，单列短时域与原始时域。"""

import numpy as np

from experiments.budget174 import CAP, base, picks, score

from .gate173_metrics import measure
from .horizon_paths import CODES, ENV, advance
from .reselect_paths import check_item


def check_sync(s, rows, js, z, room, adaptive, late):
    maximum = min(len(rows[j]["tail"]["seq"]) for j in js)
    states = {j: s for j in js}
    cmd = {j: rows[j]["cmd"] for j in js}
    estimates = {j: CAP - room + 1 for j in js}
    histories = {j: [] for j in js}
    left = room
    done = 0
    used = 0
    stop = "target"
    for depth in range(1, maximum + 1):
        active = [j for j in js if not ENV.event(states[j]) and states[j][2] < ENV.limit]
        if adaptive and sum(estimates[j] for j in active) > left:
            stop = "forecast"
            break
        if not left:
            stop = "limit"
            break
        layer = z["rounds"][used]
        used += 1
        assert layer and [v["index"] for v in layer] == active[: len(layer)]
        for v in layer:
            j = v["index"]
            assert v["cmd"] == cmd[j] and 0 < v["paid"] <= left
            states[j] = advance(states[j], cmd[j])
            assert list(states[j]) == v["arrived"]
            plan = v["plan"]
            if ENV.event(states[j]) or states[j][2] == ENV.limit:
                assert not plan and v["paid"] == 1
                status, value = ("failed", -1) if ENV.event(states[j]) else ("end", 0)
            elif not plan:
                assert v["paid"] == left
                status, value = "limit", 0
            else:
                status, value = "extended", plan["score"]
                assert plan["cost"] + 1 == v["paid"] and plan["cost"] >= 45
                assert 3 <= len(plan["paths"]) <= 7 and all(len(w) == 3 for w in plan["paths"])
                cmd[j] = plan["cmd"]
                assert cmd[j] in CODES
            assert status == v["status"]
            assert abs(rows[j]["tail"]["mass"] * ENV.gamma**depth * value - v["delta"]) < 1e-12
            left -= v["paid"]
            estimates[j] = v["paid"]
        if len(layer) < len(active) or layer[-1]["status"] == "limit":
            assert not left
            stop = "limit"
            break
        for v in layer:
            histories[v["index"]].append(v)
        done = depth
        if all(v["status"] in ("failed", "end") for v in layer):
            stop = "terminal"
            break
    assert used == len(z["rounds"]) and stop == z["stop"] and room - left == z["extra"]
    assert [v["index"] for v in z["items"]] == (js if done else [])
    for v in z["items"]:
        j = v["index"]
        hist = histories[j]
        assert v["seq"] == [k["cmd"] for k in hist] and v["cost"] == sum(
            k["paid"] for k in hist
        )
        assert v["plans"] == [k["plan"] for k in hist if k["plan"]]
        assert all(v[f] == hist[-1][f] for f in ("status", "delta", "arrived"))
        row = rows[j]
        tail = dict(row["tail"], seq=row["tail"]["seq"][:done])
        check_item(s, dict(row, tail=tail), v, v["cost"], late)


def verify(log, s, late):
    rows = log["rows"]
    assert tuple(r["cmd"] for r in rows[:5]) == CODES
    assert set(log["choices"]) == set(log["data"]) | {"A"}
    room = CAP - log["base"]
    assert 0 <= room < CAP
    for r in rows:
        assert r["cmd"] == base.command(r["action"])
        assert abs(r["fail"] + r["closed"] + r["u"] - 1) < 1e-9
        h = min(base.CFG.depth, ENV.limit - s[2])
        assert r["priority"] == base.rules(r["q"], r["A"], r["depth"], r["u"], h)["priority"]
        assert bool(r["tail"]) == (r["u"] > 0)
    js = picks(rows)
    for k, z in log["data"].items():
        assert 0 <= z["extra"] <= room
        if k in "DE" and len(js) == 2:
            check_sync(s, rows, js, z, room, k == "E", late)
        else:
            split = k == "C" and len(js) == 2
            assert z["stop"] == ("split" if split else "serial") and not z["rounds"]
            assert [v["index"] for v in z["items"]] == js
            remaining = room
            for i, v in enumerate(z["items"]):
                allocation = (room // 2 + (room % 2 if not i else 0)) if split else remaining
                check_item(s, rows[js[i]], v, allocation, late)
                remaining -= v["cost"]
            assert z["extra"] == room - remaining
    for a, i in log["choices"].items():
        items = log["data"][a]["items"] if a != "A" else []
        vals = score(rows, items)
        done = {rows[v["index"]]["cmd"]: v for v in items if v["status"] != "limit"}
        for j, r in enumerate(rows):
            if len(done) == 2 and r["cmd"] not in done:
                assert vals[j] == -np.inf
                continue
            v = done.get(r["cmd"])
            d = v["delta"] if v and rows[v["index"]]["tail"] == r["tail"] else 0
            assert abs(vals[j] - r["A"] - d) < 1e-10
        assert np.isfinite(vals[i])
        if vals[i] < max(vals):
            assert max(vals) <= 0 and max(vals) - vals[i] <= base.CFG.escape_regret + 1e-10
    if "E" in log["data"] and "D" in log["data"]:
        e, d = [log["data"][k] for k in "ED"]
        assert e["rounds"] == d["rounds"][: len(e["rounds"])] and e["extra"] <= d["extra"]
        if e["stop"] != "forecast":
            assert e == d and log["choices"]["E"] == log["choices"]["D"]


def metrics(log, a, ref, late):
    rows = log["rows"]
    z = log["data"].get(a, dict(items=[], extra=0, stop="none"))
    items = z["items"]
    done = [v for v in items if v["status"] != "limit"]
    full = [
        v
        for v in done
        if v["status"] != "extended" or len(v["seq"]) == len(rows[v["index"]]["tail"]["seq"])
    ]
    ch = log["choices"]
    m = measure(
        dict(rows=rows, choices={"A": ch["A"], "C": ch[a]}, items=items, base=log["base"]),
        "C" if a != "A" else "A",
        ref,
        late,
    )
    m["paid"] = log["base"] + z["extra"]
    depth = min((len(v["seq"]) for v in done), default=0) if len(done) == 2 else 0
    return dict(
        **m,
        eligible=len(picks(rows)),
        completed=len(done),
        pair=int(len(done) == 2),
        full=int(len(full) == 2),
        depth=depth,
        extra=z["extra"],
        stop=z["stop"],
        limited=int(z["stop"] == "limit" or any(v["status"] == "limit" for v in items)),
        forecast=int(z["stop"] == "forecast"),
        uncommitted=z["extra"] - sum(v["cost"] for v in done),
    )

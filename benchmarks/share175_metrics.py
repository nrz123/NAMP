"""只读重算 R175 配额、逐档评分和首查负修正。"""

from math import ceil

import numpy as np

from experiments.share175 import CAP, base, picks, score

from .budget174_metrics import metrics as original_metrics
from .horizon_paths import CODES, ENV
from .reselect_paths import check_item
from .return_trace import optimal


def limits(k, z, room, rows):
    """依据已实际取得的逐层结果重建可用额度，不从最终份额倒推早期可用量。"""
    items = z["items"]
    if len(items) < 2 or k == "B":
        assert z["share"] == 100 and not z["raises"] and z["stop"] == "serial"
        return ([room, room - items[0]["cost"]] if items else [])[: len(items)]
    assert z["stop"] == "split"
    share = {"C": 50, "D": 70, "E": 85, "F": 50}[k]
    changes = []
    if k == "F":
        first = items[0]
        length = len(rows[first["index"]]["tail"]["seq"])
        spent = 0
        prev = None
        for h, plan in enumerate(first["plans"], 1):
            spent += 1 + plan["cost"]
            assert spent <= ceil(room * share / 100)
            v = plan["score"]
            if h < length:
                new = max(share, 85 if v < 0 else 70 if prev is not None and v < prev else 50)
                if new != share:
                    changes.append([h, spent, new])
                    share = new
            prev = v
    assert z["raises"] == changes and z["share"] == share
    first = ceil(room * share / 100)
    return [first, room - first]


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
        assert [x["index"] for x in z["items"]] == js
        assert sum(v["cost"] for v in z["items"]) == z["extra"] <= room
        for v, cap in zip(z["items"], limits(k, z, room, rows), strict=True):
            check_item(s, rows[v["index"]], v, cap, late)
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
    if len(log["data"]) > 1 and js:
        # 同一历史下，F 走到的份额应等价于同一固定份额的实际结果。
        data = log["data"]
        fixed = {50: "C", 70: "D", 85: "E", 100: "B"}[data["F"]["share"]]
        assert data[fixed]["items"] == data["F"]["items"]
        assert log["choices"][fixed] == log["choices"]["F"]
        first = data["B"]["items"][0]
        for z in data.values():
            item = z["items"][0]
            assert item["plans"] == first["plans"][: len(item["plans"])]
            assert item["seq"] == first["seq"][: len(item["seq"])]
            assert item["status"] == "limit" or item == first


def negative_layer(item):
    if not item:
        return None
    h = next((i for i, p in enumerate(item["plans"], 1) if p["score"] < 0), None)
    return h or (len(item["seq"]) if item["status"] == "failed" else None)


def metrics(log, a, ref, late):
    raw = original_metrics(log, a, ref, late)
    for label in ("forecast", "full", "stop"):
        del raw[label]
    z = log["data"].get(a)
    items = z["items"] if z else []
    first = items[0] if items else None
    second = items[1] if len(items) > 1 else None
    neg = negative_layer(first)
    j = CODES.index(log["rows"][first["index"]]["cmd"]) if first else None
    return dict(
        **raw,
        share=z["share"] if second else None,
        raised=int(bool(z and z["raises"])),
        first=int(bool(first and first["status"] != "limit")),
        second=int(bool(second and second["status"] != "limit")),
        first_cmd=CODES[j] if j is not None else None,
        first_optimal=optimal(ref, j) if j is not None else None,
        first_safe=int(late[j] is None) if j is not None else None,
        first_depth=len(first["plans"]) + int(first["status"] in ("failed", "end"))
        if first
        else 0,
        first_target=len(log["rows"][first["index"]]["tail"]["seq"]) if first else 0,
        first_negative=neg,
        negative=int(bool(first and first["delta"] < 0)),
        failed=int(bool(first and first["status"] == "failed")),
        seen_cut=int(bool(neg and first["status"] == "limit")),
        cost1=first["cost"] if first else 0,
        cost2=second["cost"] if second else 0,
    )


def retention(x, y):
    """x 为分配组，y 为同状态 B。未完成不解释为安全。"""
    if not y["negative"]:
        assert not x["negative"]
        return "unresolved" if not y["first"] else "nonnegative"
    if x["negative"]:
        return "retained"
    assert not x["first"]
    return "seen_cut" if x["seen_cut"] else "not_seen"

"""只读 R172 的根候选和历史。计算含噪精确最优、未查档与复核档的配对偏差。"""

import numpy as np

from experiments.schedule172 import CAP, checked, evidence, scores, values

from .horizon_paths import CODES
from .return_trace import loss, optimal


def index(row):
    return CODES.index(row["cmd"])


def estimate(rows, v, i):
    # 排序分会另扣风险和缺值项。估值误差仅在原 Q 上加本次实验的外部修正。
    return rows[i]["q"] + (v[i] - rows[i]["A"])


def measure(log, arm, ref, late):
    rows = log["rows"]
    items = evidence(log, arm)
    i = log["choices"][arm]
    j = index(rows[i])
    orig = index(rows[log["choices"]["A"]])
    v = values(rows, items)
    ranked = scores(rows, items, arm == "C")
    done = checked(rows, items)
    hit = optimal(ref, j)
    old = optimal(ref, orig)
    err = estimate(rows, v, i) - ref[j]
    outside = rows[i]["cmd"] not in done
    paid = log["base"] + sum(t["cost"] for t in items)
    assert 0 < log["base"] <= paid <= CAP and np.isfinite(ranked[i])
    if arm == "C" and done:
        assert not outside
    return dict(
        cmd=CODES[j],
        hit=hit,
        regret=loss(ref, j),
        safe=int(late[j] is None),
        harmed=int(old and not hit),
        saved=int(not old and hit),
        switch=int(orig != j),
        count=len(done),
        coverage=int(any(optimal(ref, CODES.index(c)) for c in done)),
        outside=int(outside),
        unresolved=int(outside and rows[i]["tail"] is not None),
        promoted=int(outside and orig != j),
        bias=err,
        over=max(err, 0.0),
        mae=abs(err),
        limit=int(
            any(z["status"] == "limit" for z in items)
            or arm in "DR"
            and log[arm]["stop"] == "limit"
        ),
        paid=paid,
        override=int(ranked[i] < max(ranked) - 1e-10),
    )


def margins(log, ref):
    """相同复核记录下，比较 B 选出的未查档与 C 会选择的已查档。"""
    rows = log["rows"]
    items = log["fixed"]
    done = checked(rows, items)
    i, j = (log["choices"][k] for k in "BC")
    if not done or rows[i]["cmd"] in done:
        return None
    assert rows[j]["cmd"] in done
    v = values(rows, items)
    q1, q2 = (ref[index(rows[h])] for h in (i, j))
    x, y = (estimate(rows, v, h) for h in (i, j))
    gap = q1 - q2
    # 对同一个 B 未查赢家追踪 D 是否实际查到，隔离换档带来的样本变化。
    seq = log["D"]["items"]
    match = next((z for z in seq if rows[z["index"]]["cmd"] == rows[i]["cmd"]), None)
    status = match["status"] if match else "not_attempted"
    after = None
    if match and status != "limit":
        after = estimate(rows, values(rows, seq), i) - q1
    return dict(
        n=len(done),
        dynamic_status=status,
        after_error=after,
        dynamic_kept=int(rows[log["choices"]["D"]]["cmd"] == rows[i]["cmd"]),
        outside=rows[i]["cmd"],
        reviewed=rows[j]["cmd"],
        open=int(rows[i]["tail"] is not None),
        raw_gap=rows[i]["q"] - rows[j]["q"],
        score_gap=v[i] - v[j],
        adjusted_gap=x - y,
        exact_gap=gap,
        error_gap=(x - q1) - (y - q2),
        outside_error=x - q1,
        reviewed_error=y - q2,
        better=int(gap > 1e-10),
        worse=int(gap < -1e-10),
        unreviewed_opt=optimal(ref, index(rows[i])),
        reviewed_opt=optimal(ref, index(rows[j])),
    )


def trail(log, arm, ref):
    rows = log["rows"]
    data = log[arm]
    room = CAP - log["base"]
    for h, z in enumerate(data["items"]):
        i, j = data["leaders"][h : h + 2]
        k = z["index"]
        room -= z["cost"]
        done = checked(rows, data["items"][: h + 1])
        yield dict(
            round=h + 1,
            before=rows[i]["cmd"],
            probe=rows[k]["cmd"],
            after=rows[j]["cmd"],
            status=z["status"],
            delta=z["delta"],
            prior_error=rows[k]["q"] - ref[index(rows[k])],
            post_error=rows[k]["q"] + z["delta"] - ref[index(rows[k])],
            candidate_best=optimal(ref, index(rows[k])),
            cost=z["cost"],
            room=room,
            changed=int(index(rows[i]) != index(rows[j])),
            unchecked=int(rows[j]["cmd"] not in done),
            best_before=optimal(ref, index(rows[i])),
            best_after=optimal(ref, index(rows[j])),
            gain=ref[index(rows[j])] - ref[index(rows[i])],
        )


def capped(log, ref):
    """探索性回放，若动态规则最多只查两档，第三次及以后的检查改变了什么。"""
    rows = log["rows"]
    data = log["D"]
    h = min(2, len(data["items"]))
    i = data["leaders"][h]
    j = data["leaders"][-1]
    done = checked(rows, data["items"][:h])
    fixed = log["fixed"]
    return dict(
        attempts=len(data["items"]),
        same_first=int(
            bool(fixed and data["items"]) and fixed[0]["index"] == data["items"][0]["index"]
        ),
        same_start_count=min(len(fixed), len(data["items"])),
        stop=data["stop"],
        after_two=rows[i]["cmd"],
        cost_two=log["base"] + sum(z["cost"] for z in data["items"][:h]),
        same_sequence=int(
            [v["index"] for v in fixed] == [v["index"] for v in data["items"][:2]]
        ),
        outside_two=int(rows[i]["cmd"] not in done),
        two_hit=optimal(ref, index(rows[i])),
        two_loss=loss(ref, index(rows[i])),
        full=rows[j]["cmd"],
        full_hit=optimal(ref, index(rows[j])),
        full_loss=loss(ref, index(rows[j])),
        gain=ref[index(rows[j])] - ref[index(rows[i])],
    )

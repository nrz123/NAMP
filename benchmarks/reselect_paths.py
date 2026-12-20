"""只在采集后检查名义安全路径和预算。没有使用下一步真实扰动。"""

from experiments.reselect import used, values

from .horizon_paths import CODES, ENV, advance
from .return_trace import optimal


def viable(s, late):
    return not ENV.event(s) and (s[2] == ENV.limit or None in late[s])


def replay(s, seq, late):
    lost = None
    for cmd in seq:
        assert not ENV.event(s) and s[2] < ENV.limit
        if lost is None and late[s][CODES.index(cmd)] is not None:
            lost = s[2] + 1
        s = advance(s, cmd)
        if ENV.event(s):
            break
    return s, lost


def complete(s, seq, late):
    """保留全部已重选的动作，补出合法后缀并从根重放见证。"""
    y, lost = replay(s, seq, late)
    assert lost is None
    proof = list(seq)
    while y[2] < ENV.limit:
        a = CODES[late[y].index(None)]
        proof.append(a)
        y = advance(y, a)
    assert len(proof) == ENV.limit - s[2] and not ENV.event(y)
    assert replay(s, proof, late) == (y, None)
    return proof


def check_item(s, row, z, room, late):
    path = row["tail"]
    seq = z["seq"]
    plans = z["plans"]
    cost = len(seq) + sum(p["cost"] for p in plans)
    assert 0 <= cost <= z["cost"] <= room
    assert len(seq) <= len(path["seq"]) and len(plans) <= len(seq) <= len(plans) + 1
    assert seq == ([row["cmd"]] + [p["cmd"] for p in plans])[: len(seq)]
    assert all(
        3 <= len(p["paths"]) <= 7
        and all(len(w) == 3 for w in p["paths"])
        and p["cmd"] in CODES
        and p["cost"] >= 45
        for p in plans
    )
    arrived, lost = replay(s, seq, late)
    assert list(arrived) == z["arrived"] and arrived[2] == s[2] + len(seq)
    status = z["status"]
    if status == "limit":
        assert z["cost"] == room and not z["delta"] and not ENV.event(arrived)
    else:
        assert cost == z["cost"] and seq
        if status == "failed":
            assert ENV.event(arrived) and len(plans) + 1 == len(seq)
            value = -1
        elif status == "end":
            assert not ENV.event(arrived) and arrived[2] == ENV.limit
            value = 0
        else:
            assert status == "extended" and len(plans) == len(seq) == len(path["seq"])
            assert not ENV.event(arrived) and arrived[2] < ENV.limit
            value = plans[-1]["score"]
        assert abs(z["delta"] - path["mass"] * ENV.gamma ** len(seq) * value) < 1e-12
    return arrived, lost


def flow(s, row, ref, fixed, z, room, late):
    path = row["tail"]
    y, lost = check_item(s, row, z, room, late)
    old, old_lost = replay(s, path["seq"], late)
    first = CODES.index(row["cmd"])
    same = fixed["status"] == "extended"
    if same:
        assert list(old) == path["leaf"]
    first_ok = late[s][first] is None
    legacy_safe = viable(old, late)
    finished = z["status"] != "limit"
    ok = finished and viable(y, late)
    opportunity = same and first_ok and not legacy_safe
    proof = complete(s, z["seq"], late) if ok else []
    assert not ok or first_ok

    def fmt(seq):
        return "/".join(map(str, seq))

    # 从最后可挽回点另选一档，保留其前全部动作。只作事后见证。
    repair = []
    if first_ok and lost is not None:
        kept = z["seq"][: lost - s[2] - 1]
        assert kept and kept[0] == row["cmd"]
        repair = complete(s, kept, late)
        assert repair[len(kept)] != z["seq"][len(kept)]
    return dict(
        repair_witness=fmt(repair),
        x=s[0],
        y=s[1],
        cmd=row["cmd"],
        first_safe=int(first_ok),
        first_best=optimal(ref, first),
        fixed=fixed["status"],
        old_safe=int(legacy_safe),
        old_lost=old_lost,
        old_delta=fixed["delta"],
        status=z["status"],
        new_lost=lost,
        delta=z["delta"],
        cost=z["cost"],
        old_seq=fmt(path["seq"]),
        new_seq=fmt(z["seq"]),
        changed=int(z["seq"] != path["seq"][: len(z["seq"])]),
        opportunity=int(opportunity),
        recovered=int(opportunity and ok),
        new_safe=int(ok) if finished else None,
        safe_witness=fmt(proof),
    )


def choice(rows, log, arm, ref, late_row):
    actions = used(log, arm)
    scores = values(rows, actions)
    a = log["choices"]["A"]
    i = log["choices"][arm]
    base = CODES.index(rows[a]["cmd"])
    chosen = CODES.index(rows[i]["cmd"])
    base_ok = optimal(ref, base)
    hit = optimal(ref, chosen)
    change = scores[a] - rows[a]["A"]
    err = rows[i]["q"] + (scores[i] - rows[i]["A"]) - ref[chosen]
    checked = {
        rows[t["index"]]["cmd"] for t in actions if t["status"] in ("extended", "failed", "end")
    }
    return dict(
        reviewed=len(checked),
        chosen_reviewed=int(CODES[chosen] in checked),
        base_cmd=CODES[base],
        cmd=CODES[chosen],
        switch=int(chosen != base),
        hit=hit,
        regret=max(ref) - ref[chosen],
        safe=int(late_row[chosen] is None),
        safe_lost=int(late_row[base] is None and late_row[chosen] is not None),
        base_best=base_ok,
        cut=int(base_ok and change < -1e-10),
        harmed=int(base_ok and not hit),
        saved=int(not base_ok and hit),
        cut_amount=max(0.0, -change) if base_ok else None,
        over=max(0.0, err),
        mae=abs(err),
        paid=log["base"] + sum(z["cost"] for z in actions),
        override=int(scores[i] < max(scores) - 1e-10),
    )

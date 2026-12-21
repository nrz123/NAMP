"""独立回放 R176 前缀、分叉及安全见证，只在采集结束后使用精确表。"""

import numpy as np

from experiments.repair176 import CAP, applied, base, picks, score

from .gate173_metrics import measure
from .horizon_paths import CODES, ENV, advance
from .reselect_paths import check_item, complete, replay
from .return_trace import optimal
from .share175_safety import classify


def check_branch(s, row, item, room, late):
    check_item(s, row, item, room, late)
    for cmd, p in zip(item["seq"], item["plans"], strict=False):
        s = advance(s, cmd)
        assert tuple(p["state"]) == s
        codes, values = zip(*p["options"], strict=True)
        assert sorted((*codes, p["cmd"])) == sorted(CODES)
        assert sorted(values, reverse=True) == list(values) and np.isfinite(values).all()
    return room - item["cost"]


def check_schedule(s, rows, js, z, k, room, late):
    items = z["items"]
    assert [v["index"] for v in items] == js
    available = room
    h = None
    best = 0
    if items:
        first = items[0]
        row = rows[js[0]]
        room = check_branch(s, row, first, room, late)
        if first["delta"] < 0 and k != "B":
            for i, p in enumerate(first["plans"], 1):
                if i == len(first["seq"]):
                    break
                nxt = first["plans"][i]["score"] if i < len(first["plans"]) else -1
                trigger = p["score"] - nxt >= 0.10 if k == "D" else p["score"] < 0
                if trigger:
                    h = i
                    break
        if h:
            at = first["plans"][h - 1]
            y, _ = replay(s, first["seq"][:h], late)
            assert tuple(at["state"]) == y and h >= 1
            tail = row["tail"]
            suffix = dict(tail, seq=tail["seq"][h:], mass=tail["mass"] * ENV.gamma**h)
            top = first["delta"]
            limit = 2 if k == "E" else 1
            assert len(z["trials"]) <= limit
            for i, v in enumerate(z["trials"], 1):
                cmd = at["options"][i - 1][0]
                assert room and cmd != first["seq"][h] and v["index"] == js[0]
                room = check_branch(y, dict(row, cmd=cmd, tail=suffix), v, room, late)
                if v["status"] != "limit" and v["delta"] > top:
                    top = v["delta"]
                    best = i
            assert not room or len(z["trials"]) == limit
        if len(items) > 1:
            room = check_branch(s, rows[js[1]], items[1], room, late)
    assert h == z["keep"] and (h or not z["trials"]) and best == z["best"]
    assert available - room == z["extra"]


def check_choice(rows, items, i):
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


def verify(log, s, late):
    rows, data = log["rows"], log["data"]
    assert tuple(r["cmd"] for r in rows[:5]) == CODES
    assert set(log["choices"]) == set(data) | {"A"}
    room = CAP - log["base"]
    assert 0 <= room < CAP
    for r in rows:
        assert r["cmd"] == base.command(r["action"])
        assert abs(r["fail"] + r["closed"] + r["u"] - 1) < 1e-9
        h = min(base.CFG.depth, ENV.limit - s[2])
        assert r["priority"] == base.rules(r["q"], r["A"], r["depth"], r["u"], h)["priority"]
        assert bool(r["tail"]) == (r["u"] > 0)
    js = picks(rows)
    check_choice(rows, [], log["choices"]["A"])
    for k, z in data.items():
        check_schedule(s, rows, js, z, k, room, late)
        check_choice(rows, z["items"], z["shadow"])
        check_choice(rows, applied(z), log["choices"][k])
    if len(data) > 1:
        for z in data.values():
            assert z["items"][:1] == data["B"]["items"][:1]
            if not z["trials"]:
                assert z["items"] == data["B"]["items"] and z["shadow"] == log["choices"]["B"]
        assert data["E"]["trials"][:1] == data["C"]["trials"]


def metrics(log, a, ref, s, late):
    ch = log["choices"]
    rows = log["rows"]
    z = log["data"].get(
        a, dict(items=[], trials=[], keep=None, best=0, extra=0, shadow=ch["A"])
    )
    items, trials, h, best = z["items"], z["trials"], z["keep"], z["best"]
    raw = measure(
        dict(rows=rows, choices={"A": ch["A"], "C": ch[a]}, items=applied(z), base=log["base"]),
        "C" if a != "A" else "A",
        ref,
        late[s],
    )
    first = items[0] if items else None
    cmd = rows[first["index"]]["cmd"] if first else None
    correct = optimal(ref, CODES.index(cmd)) if first else 0
    before = first["delta"] if first else 0.0
    after = applied(z)[0]["delta"] if first else 0.0
    assert after >= before
    kind, lost, proof = classify(s, first["seq"], late) if before < 0 else ("other", None, [])
    done = [i for i, t in enumerate(trials, 1) if t["status"] != "limit"]
    safe = {}
    for i in done:
        seq = first["seq"][:h] + trials[i - 1]["seq"]
        assert seq[0] == cmd and seq[h] != first["seq"][h]
        if replay(s, seq, late)[1] is None:
            safe[i] = complete(s, seq, late)
            assert kind in ("later_loss", "still_safe")
    repairable = kind == "later_loss"
    alt_step = s[2] + h + 1 if h else None
    # 事后分解。若能在丧失可行性的那一步改选，备选排序至少要查几档？
    rank_at_loss = None
    rank_at_pivot = None
    if repairable:

        def safe_rank(step):
            at = first["plans"][step - s[2] - 2]
            ref_state = tuple(at["state"])
            assert ref_state[2] == step - 1
            return next(
                (
                    i
                    for i, (code, _) in enumerate(at["options"], 1)
                    if late[ref_state][CODES.index(code)] is None
                ),
                None,
            )

        rank_at_loss = safe_rank(lost)
        assert rank_at_loss
        if h and alt_step <= lost:
            rank_at_pivot = safe_rank(alt_step)
    feasible = bool(rank_at_pivot and rank_at_pivot in done)
    assert not (repairable and safe) or feasible
    if not repairable:
        reason = "other"
    elif not h:
        reason = "no_trigger"
    elif alt_step > lost:
        reason = "late"
    elif not rank_at_pivot or rank_at_pivot > (2 if a == "E" else 1):
        reason = "not_covered"
    elif not feasible:
        reason = "budget"
    elif not safe:
        reason = "lost_again"
    elif best not in safe:
        reason = "not_adopted"
    else:
        reason = "recovered"
    original = rows[ch["A"]]
    orig_optimal = optimal(ref, CODES.index(original["cmd"]))
    adj = score(rows, applied(z))[ch["A"]]
    removed = not np.isfinite(adj)
    reduced = not removed and adj < original["A"] - 1e-10
    error = rows[first["index"]]["q"] - ref[CODES.index(cmd)] if first else 0
    shadow = rows[z["shadow"]]["cmd"]
    raw["paid"] = log["base"] + z["extra"]

    def fmt(xs):
        return "/".join(map(str, xs))

    return dict(
        **raw,
        extra=z["extra"],
        cost1=first["cost"] if first else 0,
        cost2=items[1]["cost"] if len(items) > 1 else 0,
        repair_cost=sum(v["cost"] for v in trials),
        uncommitted=sum(v["cost"] for v in items + trials if v["status"] == "limit"),
        completed=sum(v["status"] != "limit" for v in items),
        first=int(bool(first and first["status"] != "limit")),
        second=int(len(items) > 1 and items[1]["status"] != "limit"),
        pair=int(len(items) == 2 and all(v["status"] != "limit" for v in items)),
        negative=int(before < 0),
        first_cmd=cmd,
        first_optimal=correct,
        original_cmd=original["cmd"],
        original_optimal=orig_optimal,
        original_cut=int(orig_optimal and reduced),
        original_excluded=int(orig_optimal and removed),
        cut_harmed=int(reduced and raw["harmed"]),
        excluded_harmed=int(removed and raw["harmed"]),
        first_error=error,
        adjusted_error=error + after,
        false_before=int(correct and before < 0),
        false_after=int(correct and after < 0),
        penalty_before=max(0.0, -before) * correct,
        penalty_after=max(0.0, -after) * correct,
        delta_before=before,
        delta_after=after,
        kind=kind,
        reason=reason,
        rank_at_loss=rank_at_loss,
        rank_at_pivot=rank_at_pivot,
        nominal_lost=lost,
        orig_seq=fmt(first["seq"]) if before < 0 else "",
        witness=fmt(proof),
        alt_step=alt_step,
        too_late=int(repairable and h is not None and alt_step > lost),
        triggered=int(h is not None),
        attempt=int(bool(trials)),
        trials=len(trials),
        finished=int(bool(done)),
        n_done=len(done),
        adopted=int(bool(best)),
        best=best,
        repairable=int(repairable),
        found=int(repairable and bool(safe)),
        recovered=int(repairable and best in safe),
        selected=int(repairable and best in safe and raw["cmd"] == cmd),
        spoiled=int(kind == "still_safe" and best and best not in safe),
        safe_trial=next(iter(safe), None),
        safe_witness=fmt(safe.get(best, next(iter(safe.values()), []))),
        shadow=shadow,
        shadow_hit=optimal(ref, CODES.index(shadow)),
        direct_switch=int(shadow != raw["cmd"]),
    )

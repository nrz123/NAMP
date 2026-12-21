"""独立回放 R177 的每个位置，核算包含完整后继规划的费用和严格提前量。"""

from experiments.early177 import CAP, applied, base, picks

from .horizon_paths import CODES, ENV
from .repair176_metrics import check_branch, check_choice
from .repair176_metrics import metrics as baseline
from .reselect_paths import replay


def negative(item):
    if not item or item["delta"] >= 0:
        return None
    return next((i for i, p in enumerate(item["plans"], 1) if p["score"] < 0), len(item["seq"]))


def expected(item, k, q):
    """第 h 个后继的评分用于决定是否改选第 h+1 个动作。"""
    first = negative(item)
    if first is None or k == "B":
        return None
    n = len(item["seq"])
    if isinstance(k, int):
        assert 1 <= k < n
        return k
    if k == "S":
        scores = [q] + [p["q"] for p in item["plans"]]
        for j, p in enumerate(item["plans"][: min(first, n - 1)], 1):
            drop = scores[j - 1] - scores[j]
            if p["fail"] >= 0.1 or drop >= 0.1 or (p["u"] >= 0.95 and drop >= 0.05):
                return j
        return first if first < n else None
    target = first - int(k)
    return max(1, target) if n > 1 and target < n else None


def check(s, rows, js, z, k, room, late):
    items = z["items"]
    assert [v["index"] for v in items] == js
    available = room
    h = None
    best = 0
    if items:
        first = items[0]
        row = rows[js[0]]
        room = check_branch(s, row, first, room, late)
        h = expected(first, k, row["q"])
        if h:
            at = first["plans"][h - 1]
            y, _ = replay(s, first["seq"][:h], late)
            assert tuple(at["state"]) == y and 1 <= h < len(first["seq"])
            tail = row["tail"]
            suffix = dict(tail, seq=tail["seq"][h:], mass=tail["mass"] * ENV.gamma**h)
            top = first["delta"]
            assert len(z["trials"]) <= 2
            for i, v in enumerate(z["trials"], 1):
                cmd = at["options"][i - 1][0]
                assert room and cmd != first["seq"][h] and v["index"] == js[0]
                room = check_branch(y, dict(row, cmd=cmd, tail=suffix), v, room, late)
                if v["status"] != "limit" and v["delta"] > top:
                    top = v["delta"]
                    best = i
            assert not room or len(z["trials"]) == 2
        if len(items) > 1:
            room = check_branch(s, rows[js[1]], items[1], room, late)
    assert h == z["keep"] and (h or not z["trials"]) and best == z["best"]
    assert available - room == z["extra"]
    assert all(
        abs(p["u"] + p["fail"] + p["closed"] - 1) < 1e-9
        and min(p["u"], p["fail"], p["closed"]) >= 0
        for v in items + z["trials"]
        for p in v["plans"]
    )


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
    seen = {}

    def branch(k, z, i):
        check(s, rows, js, z, k, room, late)
        check_choice(rows, z["items"], z["shadow"])
        check_choice(rows, applied(z), i)
        if len(data) > 1:
            assert z["items"][:1] == data["B"]["items"][:1]
            assert seen.setdefault(z["keep"], (z, i)) == (z, i)

    for k, z in data.items():
        branch(k, z, log["choices"][k])
    count = 0
    if len(data) > 1 and js:
        orig = data["B"]["items"][0]
        if orig["delta"] < 0:
            count = len(orig["seq"]) - 1
    assert set(log["sweep"]) == set(map(str, range(1, count + 1)))
    for label, record in log["sweep"].items():
        if isinstance(record, str):
            assert data[record]["keep"] == int(label)
        else:
            branch(int(label), record["data"], record["choice"])


def view(log, k):
    if isinstance(k, int):
        z = log["sweep"][str(k)]
        if not isinstance(z, str):
            return z["data"], z["choice"]
        k = z
    return log["data"].get(k), log["choices"][k]


def metrics(log, k, ref, s, late):
    """统一复用 R176 双备选的见证、负修正和原始误差口径。"""
    z, choice = view(log, k)
    label = "E" if z else "A"
    proxy = dict(
        log, choices={"A": log["choices"]["A"], label: choice}, data={"E": z} if z else {}
    )
    r = baseline(proxy, label, ref, s, late)
    trigger = negative(z["items"][0]) if z and z["items"] else None
    h = z["keep"] if z else None
    lead = trigger - h if h else None
    return dict(
        **r,
        trigger_step=s[2] + trigger + 1 if trigger else None,
        nominal_lead=r["nominal_lost"] - r["alt_step"] if h and r["repairable"] else None,
        actual_shift=lead,
        full_four=int(bool(trigger and trigger >= 5 and trigger < len(z["items"][0]["seq"]))),
        clipped=int(
            isinstance(k, str) and k in "1234" and trigger is not None and trigger - int(k) < 1
        ),
    )


def sweep(log, key, ref, s, late, out):
    info = out["offline"][-1]
    if not info["repairable"]:
        return
    lost = info["nominal_lost"]
    # 不允许回退至第一步。严格提前的合法分母会随提前量变化。
    maximum = lost - s[2] - 2
    assert maximum >= 0
    found = []
    adopted = []
    chosen = []
    for d in range(maximum + 1):
        keep = lost - s[2] - d - 1
        z = metrics(log, keep, ref, s, late)
        assert z["nominal_lead"] == d and z["paid"] <= CAP
        if z["found"]:
            found.append(d)
        if z["recovered"]:
            adopted.append(d)
        if z["selected"]:
            chosen.append(d)
        out["aligned"].append(dict(**key, lead=d, common=int(maximum >= 4), **z))
    out["attainable"].append(
        dict(
            **key,
            lost=lost,
            maximum=maximum,
            found=int(bool(found)),
            adopted=int(bool(adopted)),
            selected=int(bool(chosen)),
            positions="/".join(map(str, adopted)),
            first_optimal=info["first_optimal"],
        )
    )

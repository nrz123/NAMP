"""比较配对分支第一次改变实际调档的时刻，并分解同状态上的覆盖变化。"""

from statistics import mean

from experiments.resource178 import ARMS, base
from scenarios.shocks import Buffer

from .horizon_paths import CODES
from .return_trace import optimal


def first(x, y, q, legal):
    env = Buffer(x["case"])
    same = True
    for t, (left, right) in enumerate(zip(x["steps"], y["steps"], strict=False), 1):
        a, b = base.command(left["action"]), base.command(right["action"])
        if a != b:
            s = tuple(map(int, env.s))
            i, j = CODES.index(a), CODES.index(b)
            return dict(
                step=t,
                same_actions=int(same),
                x=s[0],
                y=s[1],
                left=a,
                right=b,
                gain=float(q[s][i] - q[s][j]),
                hit_delta=optimal(q[s], i) - optimal(q[s], j),
                viable=int(s in legal),
                safe_delta=int(a in legal.get(s, ())) - int(b in legal.get(s, ())),
            )
        same = same and left["action"] == right["action"]
        assert left["state"] == right["state"]
        env.step(left["action"])
    assert len(x["steps"]) == len(y["steps"])
    return dict.fromkeys(
        "step same_actions x y left right gain hit_delta viable safe_delta".split()
    )


def relations():
    return [(a, "A12") for a in ARMS[1:]] + [
        (a, a[0] + "12") for a in ARMS if a[0] != "A" and not a.endswith("12")
    ]


def splits(runs, q, legal, out):
    saved = {r["arm"]: r for r in runs}
    for a, b in relations():
        if a not in saved or b not in saved:
            continue
        r = saved[a]
        out["splits"].append(
            dict(
                arm=a, ref=b, case=r["case"], stream=r["stream"], **first(r, saved[b], q, legal)
            )
        )


def summarize(out):
    by = {
        table: {(r["case"], r["stream"], r["arm"]): r for r in out[table]}
        for table in ("common", "episodes")
    }
    for a, b in relations():

        def pairs(name):
            lookup = by[name]
            return [(v, lookup[c, g, b]) for (c, g, k), v in lookup.items() if k == a]

        same = pairs("common")
        runs = pairs("episodes")
        diff = [
            r
            for r in out["splits"]
            if r["arm"] == a and r["ref"] == b and r["step"] is not None
        ]
        out["changes"].append(
            dict(
                arm=a,
                ref=b,
                n=len(runs),
                won=sum(x["success"] > y["success"] for x, y in runs),
                lost=sum(x["success"] < y["success"] for x, y in runs),
                changed=len(diff),
                first=mean(r["step"] for r in diff) if diff else None,
                first_better=sum(r["hit_delta"] > 0 for r in diff),
                first_worse=sum(r["hit_delta"] < 0 for r in diff),
                safe_gained=sum(r["safe_delta"] > 0 for r in diff),
                safe_lost=sum(r["safe_delta"] < 0 for r in diff),
                states=len(same),
                switch=sum(x["cmd"] != y["cmd"] for x, y in same),
                corrected=sum(x["hit"] > y["hit"] for x, y in same),
                harmed=sum(x["hit"] < y["hit"] for x, y in same),
                longer=sum(x["l3_raw"] > y["l3_raw"] + 1e-10 for x, y in same),
                longer_direct=sum(
                    x["l3_raw"] > y["l3_raw"] + 1e-10
                    and x["l3_direct"] > y["l3_direct"] + 1e-10
                    for x, y in same
                ),
                longer_aligned=sum(
                    x["l3_raw"] > y["l3_raw"] + 1e-10
                    and x["l3_aligned"] > y["l3_aligned"] + 1e-10
                    for x, y in same
                ),
            )
        )


def response(tag, t, r, ref):
    """以 A12 为参考，比较同一决策前历史下的五档分数，另核对实际执行。"""

    def scores(log, key):
        return [v[key] for v in log["rows"][:5]]

    def diff(key):
        return [x - y for x, y in zip(scores(r, key), scores(ref, key), strict=True)]

    q = diff("q")
    d = diff("A")
    left = scores(r, "A")
    right = scores(ref, "A")
    winner = right.index(max(right))
    margin = min(right[winner] - x for j, x in enumerate(right) if j != winner)
    change = max(d) - min(d)
    return dict(
        **tag,
        step=t,
        q_changed=int(max(map(abs, q)) > 1e-10),
        score_changed=int(max(map(abs, d)) > 1e-10),
        largest_shift=max(map(abs, d)),
        gap_shift=change,
        margin=margin,
        smaller=int(change < margin),
        best_changed=int(left.index(max(left)) != winner),
        executed_changed=int(r["rows"][r["j"]]["cmd"] != ref["rows"][ref["j"]]["cmd"]),
    )


def responses(out):
    for t in (1, 8):
        for a in ARMS:
            rows = [r for r in out["response"] if r["step"] == t and r["arm"] == a]
            out["response_summary"].append(
                dict(
                    arm=a,
                    step=t,
                    n=len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in (
                            "q_changed",
                            "score_changed",
                            "smaller",
                            "best_changed",
                            "executed_changed",
                        )
                    },
                    **{
                        k: mean(r[k] for r in rows)
                        for k in ("largest_shift", "gap_shift", "margin")
                    },
                )
            )

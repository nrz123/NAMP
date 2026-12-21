"""追加的只读同状态对照。比较发生在 NAMP 实际访问的状态，不把选档命中称为闭环成功。"""

from statistics import mean

from experiments.clock179 import STEP
from scenarios.shocks import Buffer

from .clock179_controls import recede
from .horizon_paths import CODES
from .return_trace import loss, optimal


def compare(e, record, truth):
    s = tuple(e.s)
    count = record["base"]
    chosen = record["rows"][record["j"]]["cmd"]
    i = CODES.index(chosen)
    j, h, calls = recede(e, count)
    assert 0 < calls <= count and s == tuple(e.s)
    return dict(
        step=e.steps + 1,
        cmd=chosen,
        reference=CODES[j],
        cap=count,
        used=calls,
        depth=h,
        hit=optimal(truth[s], i),
        control_hit=optimal(truth[s], j),
        regret=loss(truth[s], i),
        control_regret=loss(truth[s], j),
    )


def evaluate(data, q, out):
    z = data["common"]
    e = Buffer(z["case"])
    tag = dict(case=z["case"], stream=z["stream"])
    r = data["runs"][0]
    for step, log in zip(r["steps"], r["logs"], strict=True):
        if e.steps + 1 == STEP:
            for a, option in z["options"].items():
                out["matched"].append(
                    dict(**tag, scope="same", arm=a + "12", **compare(e, option, q))
                )
        out["matched"].append(dict(**tag, scope="baseline", arm="A12", **compare(e, log, q)))
        assert e.step(step["action"]).tolist() == step["state"]


def summary(out, names):
    for scope, arms in [("baseline", names[:1]), ("same", names)]:
        for a in arms:
            rows = [r for r in out["matched"] if r["scope"] == scope and r["arm"] == a]
            out["matched_summary"].append(
                dict(
                    scope=scope,
                    arm=a,
                    n=len(rows),
                    wins=sum(r["hit"] > r["control_hit"] for r in rows),
                    losses=sum(r["hit"] < r["control_hit"] for r in rows),
                    **{
                        k: mean(r[k] for r in rows)
                        for k in (
                            "hit",
                            "control_hit",
                            "cap",
                            "used",
                            "depth",
                            "regret",
                            "control_regret",
                        )
                    },
                )
            )

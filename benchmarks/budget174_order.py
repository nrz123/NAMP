"""新增事后排序分解。相同根与两档，交叉比较修正与候选限制，停滞保护前统计。"""

import argparse
from pathlib import Path
from statistics import mean

from experiments.budget174 import ARCHIVE, NEW, WINDOW, base
from experiments.schedule172 import scores

from .flight_trials import verify_csv
from .horizon_paths import CODES
from .learning import exact
from .return_trace import loss, optimal


def variants(rows, items):
    """原分、只限制、只修正、两者均用。"""
    assert len(items) == 2 and all(v["status"] != "limit" for v in items)
    zero = [dict(v, delta=0.0) for v in items]
    return {
        name: int(scores(rows, entries, restrict).argmax())
        for name, entries, restrict in [
            ("base", [], False),
            ("restrict", zero, True),
            ("adjust", items, False),
            ("both", items, True),
        ]
    }


def audit(folder, pack):
    q = exact()
    data = []
    for i in range(len(NEW) // 2):
        for r in base.read(folder / f"batch_{i:02}.json.gz"):
            if r["arm"] != "A":
                continue
            for t, log in enumerate(r["logs"], 1):
                if t not in WINDOW:
                    continue
                s = tuple(map(int, r["steps"][t - 2]["state"]))
                rows = log["rows"]
                for a in "DE":
                    z = log["data"][a]
                    items = z["items"]
                    if len(items) != 2:
                        continue
                    assert z["rounds"] and len(z["rounds"][0]) == 2
                    idx = variants(rows, items)
                    idx["first"] = int(scores(rows, z["rounds"][0], True).argmax())
                    short = any(
                        v["status"] == "extended"
                        and len(v["seq"]) < len(rows[v["index"]]["tail"]["seq"])
                        for v in items
                    )
                    codes = [rows[v["index"]]["cmd"] for v in items]
                    d = dict(
                        case=r["case"],
                        stream=r["stream"],
                        step=t,
                        arm=a,
                        short=int(short),
                        covered=int(any(optimal(q[s], CODES.index(k)) for k in codes)),
                        protected=int(
                            rows[idx["both"]]["cmd"] != rows[log["choices"][a]]["cmd"]
                        ),
                    )
                    for k, j in idx.items():
                        cmd = rows[j]["cmd"]
                        d[k] = cmd
                        d[k + "_hit"] = optimal(q[s], CODES.index(cmd))
                        d[k + "_loss"] = round(loss(q[s], CODES.index(cmd)), 12)
                    data.append(d)
    verify_csv(folder, "order", data, pack)
    summary = []
    for a in "DE":
        for short in ("all", 0, 1):
            subset = [
                r for r in data if r["arm"] == a and (short == "all" or r["short"] == short)
            ]
            if not subset:
                continue
            for k, ref in [
                ("base", "base"),
                ("restrict", "base"),
                ("adjust", "base"),
                ("both", "restrict"),
                ("first", "both"),
            ]:
                summary.append(
                    dict(
                        arm=a,
                        short=short,
                        rule=k,
                        ref=ref,
                        n=len(subset),
                        covered=sum(r["covered"] for r in subset),
                        protected=sum(r["protected"] for r in subset),
                        hit=sum(r[k + "_hit"] for r in subset),
                        switched=sum(r[k] != r[ref] for r in subset),
                        saved=sum(r[k + "_hit"] > r[ref + "_hit"] for r in subset),
                        harmed=sum(r[k + "_hit"] < r[ref + "_hit"] for r in subset),
                        regret=round(mean(r[k + "_loss"] for r in subset), 10),
                    )
                )
    verify_csv(folder, "order_summary", summary, pack)
    print("order", len(data), "summary", len(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

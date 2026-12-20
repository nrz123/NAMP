"""事后诊断，仅分析两档均已完成复核的决策，不回写规划器。"""

import argparse
from pathlib import Path

import numpy as np

from experiments.reselect import ARCHIVE, NEW, WINDOW, base, values

from .flight_trials import verify_csv
from .horizon_paths import CODES
from .learning import exact
from .return_trace import loss, optimal


def compare(r, t, log, q):
    rows = log["rows"]
    s = tuple(map(int, r["steps"][t - 2]["state"]))
    ref = q[s]
    free = log["free"]
    codes = [rows[z["index"]]["cmd"] for z in free]
    assert len(set(codes)) == 2
    v = values(rows, free)
    i = max((i for i, x in enumerate(rows) if x["cmd"] in codes), key=v.__getitem__)
    pair = rows[i]["cmd"]

    def cmd(a):
        return rows[log["choices"][a]]["cmd"]

    a, c, d = map(cmd, "ACD")
    assert v[log["choices"]["D"]] == max(v)
    item = dict(
        case=r["case"],
        stream=r["stream"],
        step=t,
        first=codes[0],
        second=codes[1],
        has_best=int(any(optimal(ref, CODES.index(k)) for k in codes)),
        changed=int(c != d),
        outside=int(d not in codes),
        gain=ref[CODES.index(d)] - ref[CODES.index(c)],
        both_down=int(all(z["delta"] < 0 for z in free)),
        paid=log["base"] + sum(z["cost"] for z in free),
    )
    for label, k in zip(("A", "C", "D", "restricted"), (a, c, d, pair), strict=True):
        j = CODES.index(k)
        item[label] = k
        item[label + "_hit"] = optimal(ref, j)
        item[label + "_loss"] = loss(ref, j)
    return {
        k: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
        for k, v in item.items()
    }


def audit(folder, pack):
    q = exact()
    data = []
    for i in range(len(NEW) // 2):
        for r in base.read(folder / f"batch_{i:02}.json.gz"):
            if r["arm"] != "A":
                continue
            for t, log in enumerate(r["logs"], 1):
                if (
                    t in WINDOW
                    and len(log["free"]) == 2
                    and all(z["status"] != "limit" for z in log["free"])
                ):
                    data.append(compare(r, t, log, q))
    verify_csv(folder, "rivals", data, pack)
    print("rivals", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

"""对共同状态下首查行为的负修正，定位失去名义安全路径的时刻，并构造可回放续路。"""

import argparse
from pathlib import Path

from experiments.share175 import ARCHIVE, NEW, WINDOW, base

from .flight_trials import verify_csv
from .horizon_paths import CODES, ENV
from .learning import exact
from .reselect_paths import complete, replay
from .return_trace import optimal
from .root_audit import horizons


def classify(s, seq, late):
    _, lost = replay(s, seq, late)
    if None not in late[s]:
        return "no_option", lost, []
    if lost == s[2] + 1:
        proof = complete(s, [], late)
        assert proof[0] != seq[0]
        return "first_loss", lost, proof
    if lost is not None:
        kept = seq[: lost - s[2] - 1]
        assert kept
        proof = complete(s, kept, late)
        assert proof[len(kept)] != seq[len(kept)]
        return "later_loss", lost, proof
    return "still_safe", None, complete(s, seq, late)


def audit(folder, pack):
    late = horizons(ENV)[1]
    q = exact()
    data = []
    for i in range(len(NEW) // 2):
        for r in base.read(folder / f"batch_{i:02}.json.gz"):
            if r["arm"] != "A":
                continue
            for t, log in enumerate(r["logs"], 1):
                if t not in WINDOW:
                    continue
                items = log["data"]["B"]["items"]
                if not items or items[0]["delta"] >= 0:
                    continue
                s = tuple(map(int, r["steps"][t - 2]["state"]))
                z = items[0]
                cmd = z["seq"][0]
                kind, lost, proof = classify(s, z["seq"], late)

                def choice(k):
                    return log["rows"][log["choices"][k]]["cmd"]

                for a in "BCDEF":
                    first = log["data"][a]["items"][0]
                    j = CODES.index(choice(a))
                    data.append(
                        dict(
                            case=r["case"],
                            stream=r["stream"],
                            step=t,
                            arm=a,
                            x=s[0],
                            y=s[1],
                            kind=kind,
                            first_cmd=cmd,
                            original=choice("A"),
                            selected=choice(a),
                            retained=int(first["delta"] < 0),
                            b_delta=round(z["delta"], 12),
                            b_status=z["status"],
                            b_depth=len(z["seq"]),
                            first_optimal=optimal(q[s], CODES.index(cmd)),
                            hit=optimal(q[s], j),
                            safe=int(late[s][j] is None),
                            harmful=int(
                                optimal(q[s], CODES.index(choice("A"))) and not optimal(q[s], j)
                            ),
                            lost=lost,
                            path="/".join(map(str, z["seq"])),
                            witness="/".join(map(str, proof)),
                        )
                    )
    verify_csv(folder, "safety", data, pack)
    summary = []
    for a in "BCDEF":
        for kind in ("no_option", "first_loss", "later_loss", "still_safe", "all"):
            rows = [r for r in data if r["arm"] == a and (kind == "all" or r["kind"] == kind)]
            summary.append(
                dict(
                    arm=a,
                    kind=kind,
                    n=len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in ("retained", "first_optimal", "hit", "safe", "harmful")
                    },
                    original_first=sum(r["first_cmd"] == r["original"] for r in rows),
                    changed=sum(r["selected"] != r["first_cmd"] for r in rows),
                    discounted_best=sum(r["retained"] * r["first_optimal"] for r in rows),
                    rejected_best=sum(
                        r["retained"] * r["first_optimal"] * (1 - r["hit"]) for r in rows
                    ),
                    confirmed_failure=sum(r["b_status"] == "failed" for r in rows),
                )
            )
    verify_csv(folder, "safety_summary", summary, pack)
    print("safety", len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

"""事后分析。相同份额频率下打散调度与状态的对应关系，仅用于离线比较。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.share175 import ARCHIVE, ARMS, NEW
from scenarios.shocks import Buffer

from .flight_trials import verify_csv
from .reverse_audit import viable


def mixture(groups, seeds):
    # 每个决策的三种固定策略均已运行。用边际频率加权，不需抽取虚构动作。
    keys = ("hit", "regret", "safe", "negative", "first", "second", "pair", "paid")
    byseed = np.zeros((len(seeds), 4, len(keys)))
    freq = np.zeros((len(seeds), 3))
    for (case, g, t), z in groups.items():
        if z["F"]["eligible"] != "2":
            continue
        i = seeds.index(int(case))
        share = int(z["F"]["share"])
        freq[i, (50, 70, 85).index(share)] += 1
        for j, a in enumerate("CDEF"):
            byseed[i, j] += [float(z[a][k]) for k in keys]

    def compute(weights):
        counts = weights @ freq
        n = counts.sum(axis=1)[:, None]
        assert (n > 0).all()
        average = np.einsum("ws,sjk->wjk", weights, byseed) / n[:, :, None]
        mixed = np.einsum("wj,wjk->wk", counts / n, average[:, :3])
        return average[:, 3], mixed

    actual, mixed = compute(np.ones((1, len(seeds))))
    rng = np.random.default_rng(175)
    bootstrap = rng.multinomial(len(seeds), [1 / len(seeds)] * len(seeds), size=10000)
    f, m = compute(bootstrap)
    lo, hi = np.quantile(f - m, [0.025, 0.975], axis=0)
    return [
        dict(
            metric=k,
            n=int(freq.sum()),
            trend=round(actual[0, i], 10),
            mixed=round(mixed[0, i], 10),
            d=round(actual[0, i] - mixed[0, i], 10),
            lo=round(lo[i], 10),
            hi=round(hi[i], 10),
        )
        for i, k in enumerate(keys)
    ]


def audit(folder, pack):
    def read(stem):
        with (folder / f"{stem}.csv").open(encoding="utf-8") as fp:
            return list(csv.DictReader(fp))

    groups = defaultdict(dict)
    for r in read("offline"):
        groups[r["case"], r["stream"], r["step"]][r["arm"]] = r
    assert all(set(z) == set(ARMS) for z in groups.values())
    verify_csv(folder, "mixture", mixture(groups, list(NEW)), pack)
    # 方向相同的负修正可能施加给精确最优档。分层时不把负修正当作最优真值。
    effects = []
    for a in "BCDEF":
        for ref in ("A", "C", "B"):
            if ref == a:
                continue
            for kind in ("all", "additional", "missing", "both", "neither"):
                pairs = []
                for z in groups.values():
                    x, y = z[a], z[ref]
                    u, v = int(x["negative"]), int(y["negative"])
                    typ = (
                        "both"
                        if u and v
                        else "additional"
                        if u
                        else "missing"
                        if v
                        else "neither"
                    )
                    if kind == "all" or kind == typ:
                        pairs.append((x, y))
                if not pairs:
                    continue
                effects.append(
                    dict(
                        arm=a,
                        ref=ref,
                        kind=kind,
                        n=len(pairs),
                        first_optimal=sum(x["first_optimal"] == "1" for x, y in pairs),
                        chosen_first=sum(x["first_cmd"] == x["cmd"] for x, y in pairs),
                        changed=sum(x["cmd"] != y["cmd"] for x, y in pairs),
                        saved=sum(x["hit"] > y["hit"] for x, y in pairs),
                        harmed=sum(x["hit"] < y["hit"] for x, y in pairs),
                        improved_safe=sum(x["safe"] > y["safe"] for x, y in pairs),
                        worse_safe=sum(x["safe"] < y["safe"] for x, y in pairs),
                        loss_diff=round(
                            sum(float(x["regret"]) - float(y["regret"]) for x, y in pairs)
                            / len(pairs),
                            10,
                        ),
                    )
                )
    verify_csv(folder, "effects", effects, pack)
    # 用实际扰动序列判断失去路径的当步主规划方案是否仍有安全后缀。
    tapes = {}
    rows = []
    for r in read("failures"):
        c = int(r["case"])
        if c not in tapes:
            tapes[c] = viable(tuple(map(int, Buffer(c).noise)))
        s = int(r["x"]), int(r["y"]), int(r["step"]) - 1
        legal = tapes[c][s]
        assert int(r["chosen"]) not in legal and int(r["alternative"]) in legal
        rows.append(
            dict(
                case=c,
                arm=r["arm"],
                stream=r["stream"],
                step=r["step"],
                chosen=r["chosen"],
                original=r["original"],
                changed=int(r["chosen"] != r["original"]),
                original_viable=int(int(r["original"]) in legal),
            )
        )
    verify_csv(folder, "loss_origin", rows, pack)
    summarize = []
    for a in ARMS:
        lost = [r for r in rows if r["arm"] == a]
        data = [r for r in read("trajectory") if r["arm"] == a]
        summarize.append(
            dict(
                arm=a,
                failures=len(lost),
                changed_at_loss=sum(r["changed"] for r in lost),
                original_viable=sum(r["original_viable"] for r in lost),
                same_at_loss=sum(not r["changed"] for r in lost),
                viable_negative=sum(int(r["negative"]) * int(r["viable"]) for r in data),
                lost_on_negative=sum(int(r["negative"]) * int(r["lost"]) for r in data),
            )
        )
    verify_csv(folder, "loss_summary", summarize, pack)
    print("effects", len(effects), "loss origins", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

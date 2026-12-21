"""探索性合并同任务下完整规则相同的独立种子组。映射 R173 C 为 R174、R175 B。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.budget174 import ARCHIVE as R174
from experiments.gate173 import ARCHIVE as R173
from experiments.share175 import ARCHIVE

from .arrival_audit import sign_test
from .flight_trials import verify_csv


def data(folder, version):
    with (folder / "episodes.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    pairs = {}
    for r in rows:
        key = (int(r["case"]), r["stream"])
        assert key[0] // 1000 == version
        k = r["arm"]
        if version == 173 and k not in "AC":
            continue
        if version == 173 and k == "C":
            k = "B"
        assert k not in pairs.setdefault(key, {})
        pairs[key][k] = r
    assert len(pairs) == 64 and all((c, g) in pairs for c, g in pairs for g in "ab")
    return pairs


def contrast(sets, a, b):
    # 按每个轮次内的种子分层抽样，保留同种子两条流。
    rows = []
    samples = []
    # 单轮复用主检验的随机种子，跨轮分层重抽采用独立种子。
    rng = np.random.default_rng(166 if len(sets) == 1 else 175)
    groups = []
    for group in sets:
        seeds = sorted({c for c, g in group})
        diffs = []
        for c in seeds:
            tally = 0
            for g in "ab":
                r = group[c, g]
                x, y = r[a], r[b]
                d = int(x["success"]) - int(y["success"])
                rows.append(
                    (
                        int(x["success"]),
                        int(y["success"]),
                        float(x["per_step"]),
                        float(y["per_step"]),
                        d,
                    )
                )
                tally += d
            diffs.append(tally)
        groups.extend(diffs)
        samples.append(
            np.array(diffs)[rng.integers(len(seeds), size=(10000, len(seeds)))].sum(axis=1)
        )
    u, v, left, right, d = np.array(rows).T
    lo, hi = np.quantile(sum(samples) / len(rows), [0.025, 0.975])
    return dict(
        n=len(rows),
        left=int(u.sum()),
        right=int(v.sum()),
        up=int(sum(d > 0)),
        down=int(sum(d < 0)),
        d=d.mean(),
        lo=lo,
        hi=hi,
        p=sign_test(groups),
        left_cost=left.mean(),
        right_cost=right.mean(),
    )


def audit(folder, pack):
    runs = {v: data(path, v) for v, path in [(173, R173), (174, R174), (175, folder)]}
    assert len({c for data_set in runs.values() for c, g in data_set}) == 96
    out = []
    for a, b in ["BA", "CA", "CB"]:
        valid = [v for v in runs if v != 173 or a == "B"]
        for label in [*valid, "pooled"]:
            stats = contrast([runs[k] for k in (valid if label == "pooled" else [label])], a, b)
            out.append(
                dict(
                    batch=label,
                    contrast=a + "-" + b,
                    **{
                        k: round(float(v), 10) if not isinstance(v, int) else v
                        for k, v in stats.items()
                    },
                )
            )
    verify_csv(folder, "history", out, pack)
    print("history", len(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

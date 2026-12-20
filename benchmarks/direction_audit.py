"""R159。区分标签反转、训练方向覆盖、评分模型与树历史对单次选向的影响。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.direction_data import load
from benchmarks.direction_fit import LEFT, METHODS, REPEATS, RIGHT, corrections, native_updates
from benchmarks.flight_trials import verify_csv
from benchmarks.input_probe import comparison
from experiments.direction_trials import ARCHIVE
from experiments.input_trials import CASES
from experiments.ranking import CFG, TASKS

PRIMARY = "mlp3"
EPS = CFG.rank_min


def stability(r):
    """训练点比较原扰动与两次复测均值。自然测试比较两次新扰动。"""
    q = r["q"]
    a, b = q[0], q[1:].mean(axis=0)
    d = a[LEFT] - a[RIGHT]
    e = b[LEFT] - b[RIGHT]
    common = (abs(d) > EPS) & (abs(e) > EPS)
    winners = [np.max(x) - x <= EPS for x in q]
    return dict(
        task=r["task"],
        case=r["case"],
        common=int(common.sum()),
        flip=int((common & (d * e < 0)).sum()),
        first_valid=int(sum(abs(d) > EPS)),
        lost=int(sum((abs(d) > EPS) & (abs(e) <= EPS))),
        overlap=int(any(winners[0] & (b.max() - b <= EPS))),
        shared=int(np.logical_and.reduce(winners).any()),
        first_loss=b.max() - np.mean(b[winners[0]]),
        spread=np.ptp(q.mean(axis=0)),
    )


def sensitivity(rows):
    for sample, select in [
        ("train", lambda r: r["case"] in CASES),
        ("natural", lambda r: r["case"] not in CASES),
    ]:
        batch = [r for r in rows if select(r)]
        for threshold in (EPS, 0.001, 0.01):
            diffs = []
            for r in batch:
                q = r["q"]
                a, b = q[0], q[1:].mean(axis=0)
                d = a[LEFT] - a[RIGHT]
                e = b[LEFT] - b[RIGHT]
                active = (abs(d) > threshold) & (abs(e) > threshold)
                diffs.extend((d[active] * e[active] < 0).tolist())
            yield dict(
                sample=sample,
                threshold=threshold,
                pairs=len(diffs),
                reversed=sum(diffs),
                rate=np.mean(diffs) if diffs else None,
            )


def label_check(r):
    """三次扰动轮流留一。只比较同一状态上直接选方向的代价，不训练打分器。"""
    q = r["q"]
    assert q.shape == (3, 10)
    outcomes = defaultdict(list)
    for k, target in enumerate(q):
        rest = np.delete(q, k, axis=0)
        difference = target[LEFT] - target[RIGHT]
        for tag, group in [("single", rest), ("double", [rest.mean(axis=0)])]:
            for y in group:
                best = y.max() - y <= EPS
                # 预测平局取等概率随机选择的期望损失，不能按留出回报解开平局。
                outcomes[tag + "_loss"].append(target.max() - target[best].mean())
                outcomes[tag + "_hit"].append(np.mean((target.max() - target[best]) <= EPS))
                pred = y[LEFT] - y[RIGHT]
                error = np.where(abs(pred) <= EPS, 0.5, (pred * difference < 0).astype(float))
                outcomes[tag + "_pair"].append(np.mean(abs(difference) * error))
    return dict(task=r["task"], case=r["case"], **{k: np.mean(v) for k, v in outcomes.items()})


def measures(rows, change, tree):
    """轴为评分层重复号、测试点、方向。方向得分和历史 Q 分离，保留原先验偏置。"""
    q = np.stack([r["q"].mean(axis=0) for r in rows])
    safe = np.stack([r["success"].mean(axis=0) for r in rows])
    base = np.log([r["prior"] for r in rows])
    scores = np.array([r["scores"] for r in rows]) if tree else np.zeros_like(q)
    z = change + base
    order = np.lexsort((-z, -np.broadcast_to(scores, z.shape)), axis=-1)
    first = order[:, :, 0]
    index = np.arange(len(rows))
    regret = q.max(axis=1) - q[index, first]
    miss = q.max(axis=1) - q[index[:, None], order[:, :, :5]].max(axis=2)
    return dict(
        first=first,
        loss=regret,
        miss=miss,
        top=regret <= EPS,
        hit5=miss <= EPS,
        safe=safe[index, first],
        outside=(first != 2) & (first != 9),
    )


def fit_test(rows, train):
    test = [r for r, flag in zip(rows, train, strict=True) if not flag]
    result = {}
    zeros = np.zeros((REPEATS, len(test), 10))
    for tree in (True, False):
        result["raw", "raw", tree] = measures(test, zeros, tree)
    for model, change, stats in corrections(rows, train):
        for i, mode in enumerate(METHODS):
            for tree in (True, False):
                result[model, mode, tree] = measures(test, change[i :: len(METHODS)], tree)
    return result, stats


def evaluate(rows):
    """主结果在新回合测试。辅助结果按原 8 组种子交叉验证，同一状态的所有方向与扰动同折。"""
    mask = np.array([r["case"] in CASES for r in rows])
    assert mask.sum() == 48 and (~mask).sum() > 0
    natural, stats = fit_test(rows, mask)
    for mode, change in native_updates(rows[:48], rows[48:]):
        for tree in (True, False):
            natural["native", mode, tree] = measures(rows[48:], change, tree)
    heldout = defaultdict(list)
    for case in CASES:
        train = np.array([r["case"] != case for r in rows[:48]])
        assert train.sum() == 42
        fold, _ = fit_test(rows[:48], train)
        for key, data in fold.items():
            heldout[key].append(data)
    combined = {
        key: {m: np.concatenate([fold[m] for fold in folds], axis=1) for m in folds[0]}
        for key, folds in heldout.items()
    }
    return [("natural", rows[48:], natural), ("cv", rows[:48], combined)], stats


def paired(rows, data, tree):
    """先按测试点平均八次打分层结果，再按种子成组比较。"""
    key = (PRIMARY, "even3")
    pairs = [
        ((PRIMARY, a), (PRIMARY, b))
        for a, b in (
            ("even1", "top1"),
            ("even3", "top3"),
            ("even3", "even1"),
            ("wide1", "even3"),
            ("all3", "all1"),
            ("all3", "even3"),
            ("even3", "raw"),
            ("all3", "raw"),
        )
    ]
    pairs.extend((key, (m, "even3")) for m in ("linear3", "mlp0", "mlp1", "mlp2"))
    # 补充比较相邻输入组，保持主分析与采样不变。
    for i in (1, 2, 4):
        pairs.append(((f"mlp{i}", "even3"), (f"mlp{i - 1}", "even3")))
    for left, right in pairs:
        if right[1] == "raw":
            right = ("raw", "raw")
        a, b = [data[(*k, tree)]["loss"].mean(axis=0) for k in (left, right)]
        yield dict(
            method="/".join(left),
            base="/".join(right),
            **comparison(a, b, [r["case"] for r in rows]),
        )


def summarize(dataset, rows, data, tables):
    metrics = ("top", "hit5", "loss", "miss", "safe", "outside")
    for (model, mode, tree), result in data.items():
        name = "tree" if tree else "prior"
        key = dict(sample=dataset, ranking=name, model=model, mode=mode)
        fields = {m: result[m].mean() for m in metrics}
        tables["summary"].append(
            dict(
                **key,
                n=len(rows),
                **fields,
                rep_sd=result["loss"].mean(axis=1).std(),
                distinct=np.mean([len(set(x)) for x in result["first"]]),
            )
        )
        if model not in ("raw", "native", PRIMARY):
            continue
        if tree:
            for task in TASKS:
                mask = np.array([r["task"] == task for r in rows])
                if mask.any():
                    tables["tasks"].append(
                        dict(
                            **key,
                            task=task,
                            n=int(mask.sum()),
                            **{m: result[m][:, mask].mean() for m in metrics},
                        )
                    )
        for i, r in enumerate(rows):
            tables["selected"].append(
                dict(
                    **key,
                    task=r["task"],
                    case=r["case"],
                    indices=" ".join(map(str, result["first"][:, i])),
                    **{m: result[m][:, i].mean() for m in metrics},
                )
            )
        if mode in ("raw", "even3", "all3"):
            for j in range(10):
                tables["choices"].append(
                    dict(**key, index=j, fraction=np.mean(result["first"] == j))
                )
    for tree in (True, False):
        for item in paired(rows, data, tree):
            tables["comparisons"].append(
                dict(sample=dataset, ranking="tree" if tree else "prior", **item)
            )
    for model, mode, tree in data:
        if not tree:
            continue
        a, b = data[model, mode, True], data[model, mode, False]
        tables["history"].append(
            dict(
                sample=dataset,
                model=model,
                mode=mode,
                changed=np.mean(a["first"] != b["first"]),
                loss_change=np.mean(a["loss"] - b["loss"]),
                safe_change=np.mean(a["safe"] - b["safe"]),
                better=np.mean(a["loss"] < b["loss"] - EPS),
                worse=np.mean(a["loss"] > b["loss"] + EPS),
            )
        )


def limits(r):
    q = r["q"].mean(axis=0)
    safe = r["success"].mean(axis=0)
    scores = np.array(r["scores"])
    possible = scores == scores.max()
    return dict(
        task=r["task"],
        case=r["case"],
        eligible=int(possible.sum()),
        best_allowed=int(q.max() - q[possible].max() <= EPS),
        floor=q.max() - q[possible].max(),
        common_loss=q.max() - max(q[2], q[9]),
        best_safe=safe.max(),
        allowed_safe=safe[possible].max(),
        best=" ".join(map(str, np.flatnonzero(q.max() - q <= EPS))),
    )


def audit(folder, source=None):
    rows, summary = load(folder, source)
    tables = defaultdict(list)
    tables.update(
        cases=summary,
        noise=[stability(r) for r in rows],
        sensitivity=list(sensitivity(rows)),
        limits=[limits(r) for r in rows],
    )
    for r in rows:
        for j in range(10):
            q = r["q"][:, j]
            tables["values"].append(
                dict(
                    task=r["task"],
                    case=r["case"],
                    index=j,
                    first=q[0],
                    second=q[1],
                    third=q[2] if len(q) == 3 else None,
                    mean=q.mean(),
                    safe=r["success"][:, j].mean(),
                    visits=r["visits"][j],
                    score=r["scores"][j],
                    prior=r["prior"][j],
                )
            )
    tables["leave_one"] = [label_check(r) for r in rows[:48]]
    for metric in ("loss", "pair"):
        d = tables["leave_one"]
        tables["label_change"].append(
            dict(
                metric=metric,
                **comparison(
                    [x["double_" + metric] for x in d],
                    [x["single_" + metric] for x in d],
                    [x["case"] for x in d],
                ),
            )
        )
    results, tables["exposure"] = evaluate(rows)
    for group, subset, data in results:
        summarize(group, subset, data, tables)
    for name, table in tables.items():
        for row in table:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    assert np.isfinite(v)
                    row[k] = round(float(v), 10)
        verify_csv(folder, name, table, bool(source))
        print(name, len(table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

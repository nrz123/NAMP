"""R158。复算离线输入对照。新增输入从未参与轨迹生成或真实在线训练。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.input_dataset import dataset, pack
from benchmarks.input_folds import diagnostics, limits
from benchmarks.input_probe import (
    AXES,
    MAIN,
    PENALTY,
    SUBSETS,
    comparison,
    design,
    order,
    preference,
    rank_metrics,
    residual,
    standardized,
)
from experiments.input_features import ARCHIVE
from experiments.input_trials import CASES
from experiments.ranking import CFG, TASKS

METHODS = {v: k for k, v in MAIN.items()}


def evaluate(r, correction):
    """增加项只改变 C 先验。保留 PUCT 及旧历史对先验的修正，冻结评测探索项为零。"""
    z = (r["logits"] + correction)[r["heads"]]
    if r["kind"] == "pair":
        margin = z @ np.subtract(r["target"], r["other"])
        correct = float(margin * r["gap"] > 0) + 0.5 * (margin == 0)
        yield "pair", dict(top=correct, loss=(1 - correct) * abs(r["gap"]))
        return
    rank = np.argsort(-z, kind="stable")
    yield r["kind"], rank_metrics(r["q"], rank)
    if r["kind"] == "new":
        adjusted = np.log(r["prior"]) + correction[r["heads"]]
        final = order(adjusted, r["scores"])
        metrics = rank_metrics(r["q"], final)
        yield "tree", dict(**metrics, success=r["success"][final[0]])


def matrix(rows, train):
    blocks = {k: standardized([r["blocks"][k] for r in rows], train) for k in "DVERU"}
    blocks["A"] = standardized([np.r_[r["blocks"]["E"], r["blocks"]["R"]] for r in rows], train)
    z = standardized([r["hidden"] for r in rows], train)
    blocks["C"] = np.column_stack((np.ones(len(rows)), z))
    return blocks


def valid(r):
    return abs(r["gap"]) > CFG.rank_min


def predict(rows):
    train = np.array([r["kind"] == "train" and valid(r) for r in rows])
    blocks = matrix(rows, train)
    fit = [r for r, flag in zip(rows, train, strict=True) if flag]
    logits = np.array([r["logits"] for r in fit])
    diff = np.array([preference(r) for r in fit])
    gap = np.array([r["gap"] for r in fit])
    weights = abs(gap) / (CFG.rank_scale + abs(gap))
    weights *= [0.25 if len(r["matrix"]) == 2 else 1.0 for r in fit]
    assert len(fit) == 224
    # 主分析固定正则，全部因子组合均运行；额外检查更弱、更强的正则。
    specs = [("raw", PENALTY)] + [(s, PENALTY) for s in SUBSETS + ["DE", "DR"]]
    specs += [(s, a) for a in (1.0, 100.0) for s in MAIN.values()]
    for subset, penalty in specs:
        correction = np.zeros((len(rows), 10))
        if subset != "raw":
            x = design(blocks, subset)
            b = residual(x[train], logits, diff, gap, weights, penalty)
            correction = x @ b
        for i, r in enumerate(rows):
            if r["kind"] == "train" or (r["kind"] == "pair" and not valid(r)):
                continue
            for scope, result in evaluate(r, correction[i]):
                yield dict(
                    model=METHODS.get(subset, subset),
                    penalty=penalty,
                    scope=scope,
                    task=r["task"],
                    stream=r["stream"],
                    case=r["case"],
                    side=r["side"],
                    **result,
                )


def summarize(rows, **ids):
    result = dict(**ids, n=len(rows))
    for k in ("top", "hit5", "loss", "lost5", "success"):
        if k not in rows[0]:
            result[k] = None
        else:
            values = [r[k] for r in rows]
            result[k] = np.mean(values) if k in ("loss", "lost5") else sum(values)
    return result


def reports(records):
    scopes = ("pair", "exact", "peak", "new", "tree")
    versions = list(dict.fromkeys((r["model"], r["penalty"]) for r in records))
    main = ["raw", *MAIN]
    for scope in scopes:
        data = [r for r in records if r["scope"] == scope]
        for m, reg in versions:
            sample = [r for r in data if (r["model"], r["penalty"]) == (m, reg)]
            yield "summary", summarize(sample, scope=scope, model=m, penalty=reg)
            if m not in main or reg != PENALTY:
                continue
            for r in sample:
                yield (
                    "predictions",
                    {
                        k: r.get(k)
                        for k in (
                            "scope",
                            "task",
                            "case",
                            "stream",
                            "side",
                            "model",
                            "selected",
                            "top",
                            "hit5",
                            "loss",
                            "lost5",
                            "success",
                        )
                    },
                )
            if scope in ("new", "tree", "pair"):
                for t in TASKS:
                    chosen = [r for r in sample if r["task"] == t]
                    if chosen:
                        yield "tasks", summarize(chosen, scope=scope, model=m, task=t)
        if scope in ("peak", "exact"):
            continue

        def losses(name):
            return np.array(
                [r["loss"] for r in data if r["model"] == name and r["penalty"] == PENALTY]
            )

        cases = [r["case"] for r in data if r["model"] == "raw"]
        for after, before in [
            ("C0", "raw"),
            ("C1", "C0"),
            ("C2", "C1"),
            ("C3", "C1"),
            ("DE", "C1"),
            ("DR", "C1"),
            ("C4", "DVA"),
            ("C4", "C0"),
            ("C4", "raw"),
        ]:
            yield (
                "changes",
                dict(
                    scope=scope,
                    added=after,
                    base=before,
                    **comparison(losses(after), losses(before), cases),
                ),
            )
        for axis in AXES:
            deltas = []
            for s in SUBSETS:
                if axis in s:
                    continue
                full = "".join(k for k in AXES if k in s or k == axis)
                deltas.append(losses(METHODS.get(full, full)) - losses(METHODS.get(s, s)))
            arr = np.array(deltas)
            avg = arr.mean(axis=0)
            yield (
                "factorial",
                dict(
                    scope=scope,
                    block=axis,
                    improved=int(sum(arr.mean(axis=1) < -1e-12)),
                    **comparison(avg, 0, cases),
                ),
            )


def coverage(rows):
    for kind in ("train", "pair", "exact", "peak", "new"):
        data = [r for r in rows if r["kind"] == kind and ("gap" not in r or valid(r))]
        points = [r["snapshot"]["points"] for r in data]
        yield dict(
            scope=kind,
            n=len(data),
            assigned=sum(any(p["assigned"] for p in ps) for ps in points),
            hint=sum(any(p["hint"] is not None for p in ps) for ps in points),
            terminal=sum(any(p["events"] for p in ps) for ps in points),
            positive=sum(any(s > 0 for p in ps for s, _, _ in p["events"]) for ps in points),
            reward=sum(any(p["reward"] for p in ps) for ps in points),
            variance=sum(any(p["var"] is not None for p in ps) for ps in points),
        )


def separability(rows):
    for kind in ("exact", "peak"):
        data = [r for r in rows if r["kind"] == kind]
        for a, b in zip(data[::2], data[1::2], strict=True):
            assert (a["task"], a["case"], a["stream"]) == (b["task"], b["case"], b["stream"])
            assert a["matrix"] == b["matrix"] and a["side"] < b["side"]
            gaps = [r["q"].max() - r["q"] for r in (a, b)]
            yield dict(
                scope=kind,
                task=a["task"],
                case=a["case"],
                stream=a["stream"],
                conflict=int(np.minimum.reduce(np.maximum(*gaps)) > CFG.rank_min),
                **{
                    k: int(not np.allclose(a["blocks"][k], b["blocks"][k], atol=1e-12, rtol=0))
                    for k in "DVERU"
                },
            )


def audit(folder, source=None):
    if source:
        folder.mkdir(exist_ok=True, parents=True)
        pack(folder, source)
    rows = dataset(folder)
    records = list(predict(rows))
    assert len([r for r in records if r["scope"] == "pair" and r["model"] == "raw"]) == 49
    tables = {"coverage": list(coverage(rows)), "separation": list(separability(rows))}
    counts = Counter(
        j
        for r in rows
        if r["kind"] == "train" and valid(r)
        for j in np.flatnonzero(preference(r))
    )
    tables["slots"] = [dict(slot=i, training_pairs=counts[i]) for i in range(10)]
    for name, result in reports(records):
        tables.setdefault(name, []).append(result)
    fresh = [r for r in rows if r["kind"] == "new"]
    assert {r["case"] for r in fresh} == set(CASES)
    tables["folds"], tables["fold_predictions"] = diagnostics(
        fresh, evaluate, matrix, summarize
    )
    tables["limits"] = list(limits(fresh))
    tables["returns"] = [
        dict(
            task=r["task"],
            case=r["case"],
            stream=r["stream"],
            step=r["step"],
            index=j,
            head=r["heads"][j],
            score=r["q"][j],
            safe=r["success"][j],
            tree=r["scores"][j],
            prior=r["prior"][j],
        )
        for r in fresh
        for j in range(10)
    ]
    for name, table in tables.items():
        for row in table:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    row[k] = round(float(v), 10)
        verify_csv(folder, name, table, bool(source))
        print(name, len(table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

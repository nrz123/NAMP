"""只读预警验证。严格区分本步断路和未来断路。"""

import numpy as np

from experiments.early177 import alarm

from .horizon_paths import ENV
from .reselect_paths import replay

SIGNALS = {"fail": 0.10, "u": 0.95, "drop": 0.10, "joint": 1, "negative": 1}


def features(p, previous):
    q = p["q"]
    drop = previous - q if previous is not None else None
    joint = alarm(p["fail"], p["u"], drop or 0)
    return dict(
        fail=p["fail"],
        u=p["u"],
        q=q,
        drop=drop,
        joint=int(joint),
        negative=int(p.get("score", p.get("A")) < 0),
    )


def actual(out, r, lost):
    history = []
    prev = None
    for t, log in enumerate(r["logs"], 1):
        chosen = log["rows"][log["choices"]["A"]]
        # 补充诊断仅使用实际计划时已可见的五个代表动作，避免拟合动作重复计数。
        rows = log["rows"][:5]
        out["signals"].append(
            dict(
                case=r["case"],
                stream=r["stream"],
                step=t,
                lost=lost,
                lead=lost - t if lost else None,
                cmd=chosen["cmd"],
                max_fail=max(v["fail"] for v in rows),
                mean_u=sum(v["u"] for v in rows) / 5,
                drop2=history[-2] - chosen["q"] if len(history) >= 2 else None,
                low_q=-chosen["q"],
                **features(chosen, prev),
            )
        )
        if lost == t:
            break
        history.append(chosen["q"])
        prev = chosen["q"]


def nominal(out, key, log, s, late):
    """原首查实际推进过的动作，包括有限额度中断前已选择的动作。"""
    items = log["data"]["B"]["items"]
    if not items or not items[0]["seq"]:
        return
    first = items[0]
    _, lost = replay(s, first["seq"], late)
    if None not in late[s] or lost == s[2] + 1:
        return
    prev = log["rows"][first["index"]]["q"]
    n = len(first["seq"])
    for h, p in enumerate(first["plans"][: n - 1], 1):
        t = s[2] + h + 1
        assert first["seq"][h] == p["cmd"]
        out["nominal_signals"].append(
            dict(
                **key,
                at=t,
                cmd=p["cmd"],
                last=s[2] + n,
                lost=lost,
                lead=lost - t if lost else None,
                **features(p, prev),
            )
        )
        if t == lost:
            break
        prev = p["q"]


def ratio(a, b):
    return a / b if b else None


def auc(yes, no, name, seeds, draws, clock):
    """AUC 算半个平局。分时刻计算时只配对相同控制步的正负例。"""
    if not yes or not no:
        return None, None, None, None

    def column(rows, k):
        return np.array([r[k] for r in rows])

    pos = column(yes, name)[:, None]
    neg = column(no, name)[None, :]
    wins = (pos > neg) + 0.5 * (pos == neg)
    match = column(yes, clock)[:, None] == column(no, clock)[None, :]
    codes = {s: i for i, s in enumerate(seeds)}

    def group(data):
        return np.array([codes[r["case"]] for r in data])

    pairs = group(yes)[:, None] * len(codes) + group(no)[None, :]

    def cluster(value):
        matrix = np.bincount(pairs.ravel(), weights=value.ravel(), minlength=len(codes) ** 2)
        return matrix.reshape((len(codes), len(codes)))

    den, num = cluster(match), cluster(match * wins)

    def sample(m):
        return ((draws @ m) * draws).sum(axis=1)

    weights = sample(den)
    ix = weights > 0
    if not ix.any():
        return float(wins.mean()), None, None, None
    lo, hi = np.quantile(sample(num)[ix] / weights[ix], [0.025, 0.975])
    return float(wins.mean()), num.sum() / den.sum(), lo, hi


def signal_summary(out, seeds):
    # 每组种子抽样同时保留训练流、整条时序及同一状态的重复机会。
    draws = np.random.default_rng(177).multinomial(
        len(seeds), np.ones(len(seeds)) / len(seeds), 10000
    )
    for source, clock in [("signals", "step"), ("nominal_signals", "at")]:
        data = [r for r in out[source] if r["drop"] is not None]
        for h in range(5):
            # h>0 时严格只在本步执行后仍有解的时刻预测未来。
            pos = [
                r for r in data if r["lead"] is not None and (1 if h else 0) <= r["lead"] <= h
            ]
            neg = [
                r
                for r in data
                if (r["lead"] is None or r["lead"] > h)
                and r[clock] + h <= r.get("last", ENV.limit)
            ]
            for name, threshold in SIGNALS.items():
                tp = sum(r[name] >= threshold for r in pos)
                fp = sum(r[name] >= threshold for r in neg)
                overall, matched, lo, hi = auc(pos, neg, name, seeds, draws, clock)
                out["warning"].append(
                    dict(
                        source=source,
                        horizon=h,
                        signal=name,
                        positives=len(pos),
                        negatives=len(neg),
                        tp=tp,
                        fp=fp,
                        recall=ratio(tp, len(pos)),
                        false_rate=ratio(fp, len(neg)),
                        precision=ratio(tp, tp + fp),
                        auc=overall,
                        matched_auc=matched,
                        lo=lo,
                        hi=hi,
                    )
                )
                exact = [r for r in pos if r["lead"] == h]
                out["lead_hits"].append(
                    dict(
                        source=source,
                        lead=h,
                        signal=name,
                        n=len(exact),
                        hits=sum(r[name] >= threshold for r in exact),
                        mean=float(np.mean([r[name] for r in exact])) if exact else None,
                    )
                )

            if source == "signals" and all("drop2" in r for r in data):
                # 补充分析均在有两步历史的同一风险集上评估。
                yes = [r for r in pos if r["drop2"] is not None]
                no = [r for r in neg if r["drop2"] is not None]
                for name in ("fail", "u", "max_fail", "mean_u", "low_q", "drop", "drop2"):
                    overall, matched, lo, hi = auc(yes, no, name, seeds, draws, clock)
                    out["exploratory"].append(
                        dict(
                            horizon=h,
                            signal=name,
                            positives=len(yes),
                            negatives=len(no),
                            auc=overall,
                            matched_auc=matched,
                            lo=lo,
                            hi=hi,
                        )
                    )
        for lead in [None, 0, 1, 2, 3, 4]:
            z = [r for r in data if (lead is None or r["lead"] == lead)]
            out["saturation"].append(
                dict(
                    source=source,
                    lead=lead,
                    n=len(z),
                    zero_fail=sum(r["fail"] < 1e-10 for r in z),
                    full_u=sum(r["u"] >= 1 - 1e-10 for r in z),
                    all_zero_fail=sum(r["max_fail"] < 1e-10 for r in z)
                    if source == "signals" and z and "max_fail" in z[0]
                    else None,
                    all_full_u=sum(r["mean_u"] >= 1 - 1e-10 for r in z)
                    if source == "signals" and z and "mean_u" in z[0]
                    else None,
                )
            )

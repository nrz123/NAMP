"""Reproduce R198 archives, physical measurements, training feedback and paired results."""

import argparse
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

from scipy.stats import binomtest

from benchmarks.flight197 import table
from benchmarks.flight198_cases import case, pool_motion, prior_goals
from benchmarks.flight198_feedback import feedback
from experiments.flight197_axes import AXES
from experiments.flight198 import ARMS, DISTANCES, ROOT, TEST
from experiments.flight198_run import DIRECTIONS


def paired(a, b):
    win = sum(x and not y for x, y in zip(a, b, strict=True))
    loss = sum(y and not x for x, y in zip(a, b, strict=True))
    return dict(
        win=win,
        loss=loss,
        delta_pp=100 * (win - loss) / len(a),
        p=binomtest(win, win + loss).pvalue if win + loss else 1.0,
    )


def results(rows, ranks):
    for distance in (*DISTANCES, "all"):
        base = [r for r in rows if distance in ("all", r["distance"]) and r["arm"] == "parent"]
        for arm in (*ARMS, *DIRECTIONS):
            seq = [r for r in rows if distance in ("all", r["distance"]) and r["arm"] == arm]
            assert [(r["seed"], r["distance"]) for r in base] == [
                (r["seed"], r["distance"]) for r in seq
            ]
            n = sum(s["steps"] for s in seq)
            hit = [x["event"] == 1 for x in seq]
            info = paired(hit, [s["event"] == 1 for s in base])
            if distance == "all":
                info["p"] = ""  # repeated starts at three distances
            labels = [
                r for r in ranks if distance in ("all", r["distance"]) and r["arm"] == arm
            ]
            auc = [float(z["auc"]) for z in labels if z["auc"] != ""]
            yield dict(
                distance=distance,
                arm=arm if arm in ARMS else AXES[DIRECTIONS.index(arm)],
                n=len(seq),
                success=sum(hit),
                unsafe=sum(x["event"] == -1 for x in seq),
                **info,
                steps=n,
                calls=sum(x["calls"] for x in seq) / n,
                cpu_ms=sum(x["cpu"] for x in seq) * 1000 / n,
                **{
                    k: sum(r[k] for r in seq)
                    for k in ("fine", "coarse", "strict", "initial_strict", "root", "nodes")
                },
                max_calls=max(r["max_calls"] for r in seq),
                max_cpu=max(r["max_cpu"] for r in seq),
                prior_changed=sum(r["changed"] for r in labels) if labels else "",
                direction_changed=sum(r["direction_changed"] for r in labels) if labels else "",
                tv=mean(float(r["tv"]) for r in labels) if labels else "",
                axis_success=sum(r["predicted_success"] for r in labels) if labels else "",
                informative=len(auc) if labels else "",
                auc=mean(auc) if auc else "",
            )


def motion_stats(motion):
    summaries = []
    depth = []
    for k in (*range(3), None):
        for windy in (False, True):
            subset = [r for r in motion if r["wind"] == windy and k in (r["k"], None)]
            meta = dict(
                distance="all" if k is None else DISTANCES[k],
                physics="wind" if windy else "nominal",
            )
            for key in (*(f"level{i}" for i in range(4)), *AXES):
                seq = [r for r in subset if r["key"] == key]
                assert len(seq) == len(TEST) * (3 if k is None else 1)
                summaries.append(dict(**meta, chart=key, **pool_motion(seq)))
            for group in ("adaptive", "axis"):
                cnt = Counter()
                for r in subset:
                    if (group == "adaptive" and r["key"] in ("level1", "level2", "level3")) or (
                        group == "axis" and r["key"] in AXES
                    ):
                        cnt.update(r["counts"])
                for i, label in enumerate(("1-3", "4-6", "7-10", "11-12")):
                    for kind in ("direct", "borrowed"):
                        n = cnt[kind + str(i)]
                        yes = cnt[kind + str(i) + "_one"]
                        depth.append(
                            dict(
                                **meta,
                                group=group,
                                depth=label,
                                kind=kind,
                                n=n,
                                one=yes,
                                rate=yes / n if n else "",
                            )
                        )
    return summaries, depth


def replays(goals):
    for arm in ("R197", *ARMS):
        for d in (*DISTANCES, "all"):
            records = [r for r in goals if r["arm"] == arm and d in ("all", r["distance"])]
            for label in ("all", "within", "screened") if arm == "R197" else ("all", "within"):
                rows = [
                    r
                    for r in records
                    if label == "all"
                    or label == "within"
                    and r["within"]
                    or label == "screened"
                    and r["screened"] == "True"
                ]
                if not rows:
                    continue
                yield dict(
                    arm=arm,
                    distance=d,
                    subset=label,
                    n=len(rows),
                    cases=len(set((r["distance"], r["seed"]) for r in rows)),
                    has_borrow=sum(r["borrowed"] > 0 for r in rows),
                    mean_depth=mean(r["depth"] for r in rows),
                    nominal=sum(r["nominal_event"] == 1 for r in rows),
                    wind=sum(r["wind_event"] == 1 for r in rows),
                    both=sum(r["nominal_event"] == r["wind_event"] == 1 for r in rows),
                    nominal_exact=sum(r["nominal_exact"] for r in rows),
                    wind_exact=sum(r["wind_exact"] for r in rows),
                    nominal_prefix=mean(r["nominal_match"] for r in rows),
                    wind_prefix=mean(r["wind_match"] for r in rows),
                )


def collect(root, folder, workers):
    out = feedback(root)
    goals = prior_goals(root, folder)
    episodes = []
    motion = []
    ranks = []
    with get_context("fork").Pool(workers) as pool:
        for a, b, g, r in pool.imap(case, [(root, folder, c) for c in TEST]):
            episodes.extend(a)
            motion.extend(b)
            goals.extend(g)
            ranks.extend(r)
    summaries, depth = motion_stats(motion)
    out.update(
        summary=list(results(episodes, ranks)),
        motion=summaries,
        depth=depth,
        ranking=ranks,
        goals=goals,
        replay=list(replays(goals)),
    )
    for k, distance in enumerate(DISTANCES):
        out["flights_" + str(k)] = [r for r in episodes if r["distance"] == distance]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    for name, rows in collect(args.root, args.stage, args.workers).items():
        table(args.root / (name + ".csv"), rows, bool(args.stage))
        print(name, len(rows))

"""Rebuild or check R197, including same-state and single-axis counterfactuals."""

import argparse
import csv
import io
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from benchmarks.flight197_verify import action_results, load
from experiments.flight197 import DISTANCES, ROOT, TEST, TRAIN
from experiments.flight197_actions import run_actions
from experiments.flight197_axes import AXES
from experiments.flight197_run import ARMS, flags
from experiments.hover181 import stream


def table(path, rows, write):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                for k, v in row.items()
            }
        )
    if write:
        path.write_text(out.getvalue(), encoding="utf-8")
    elif path.read_text(encoding="utf-8") != out.getvalue():
        raise AssertionError(path)


def angular(v):
    x = np.asarray(v)
    return (x[3:6].sum() + x[9:12].sum()) / x.sum()


def summary(zs):
    rs = [s for z in zs for s in z["records"]]
    hits = [s for s in rs if s["strict"]]
    cf = [s["counter"] for s in hits if "counter" in s]
    finals = [p[-1] for s in rs for p in s["paths"] if p]
    return dict(
        n=len(zs),
        success=sum(z["event"] == 1 for z in zs),
        fail=sum(z["event"] == -1 for z in zs),
        timeout=sum(z["event"] == 0 for z in zs),
        decisions=len(rs),
        start_fine=sum(z["records"][0]["fine"] for z in zs),
        start_strict=sum(z["records"][0]["strict"] for z in zs),
        **{
            key: sum(s[key] for s in rs)
            for key in ("fine", "coarse", "projected", "moved", "extra", "strict", "inferred")
        },
        strict_cases=sum(any(s["strict"] for s in z["records"]) for z in zs),
        strict_probed=len(cf),
        v_changed=sum(abs(t["dv"]) > 1e-9 for t in cf),
        v_up=sum(t["dv"] < -1e-9 for t in cf),
        q_changed=sum(t["dq"] > 1e-9 for t in cf),
        best_changed=sum(t["best"] for t in cf),
        action_changed=sum(t["changed"] for t in cf),
        calls=mean(s["calls"] for s in rs),
        cpu_ms=1000 * mean(s["cpu"] for s in rs),
        max_calls=max(s["calls"] for s in rs),
        max_cpu_ms=1000 * max(s["cpu"] for s in rs),
        angular_share=angular(np.sum(finals, axis=0)) if finals else "",
        restored_nodes=sum(z["metrics"].get("restored_puct_context_hits", 0) for z in zs),
    )


def paired(data, a):
    def item(g):
        return g["post"]["coast"] if a == "coast" else g[a]

    diff = [int(g["post"]["event"] == 1) - int(item(g)["event"] == 1) for g in data]
    win, loss = diff.count(1), diff.count(-1)

    def paths(z):
        return [s["paths"] for s in z["records"]]

    def actions(z):
        return [s["action"] for s in z["records"]]

    return dict(
        vs=a,
        post=sum(g["post"]["event"] == 1 for g in data),
        base=sum(item(g)["event"] == 1 for g in data),
        win=win,
        loss=loss,
        delta_pp=100 * mean(diff),
        mcnemar=binomtest(win, win + loss).pvalue if win + loss else 1.0,
        paths_differ=sum(paths(g["post"]) != paths(item(g)) for g in data)
        if a != "coast"
        else "",
        actions_differ=sum(actions(g["post"]) != actions(item(g)) for g in data)
        if a != "coast"
        else "",
    )


def probe_row(z):
    b = z["flights"]["post"]
    fine = z["flights"]["fine"]
    for entry in z["probes"]:
        t = entry["step"]
        r = b["records"][t]
        x = entry["local_fine"]
        cf = r["counter"]
        hits = [
            (i, int(k), j)
            for i, parts in enumerate(entry["edges"])
            for k, v in parts.items()
            for j in v
        ]
        first = min(row[2][0] for row in hits)
        start = np.array(b["records"][t - 1]["state"] if t else b["start"])
        # Conservative horizontal envelope. Thrust <= 13.81 m/s². Six semi-implicit
        # 25 ms substeps per command. Include all realized inter-step wind impulses.
        from scenarios.flight197 import Flight

        e = Flight(b["seed"], b["distance"])
        steps = 6 * first
        dt = 0.025
        wind = sum(
            0.15 * (first - 1 - i) * np.linalg.norm(w[:2])
            for i, w in enumerate(e.wind[t : t + first - 1])
        )
        radius = np.linalg.norm(start[:2] - np.array(b["goal"])[:2]) - e.radius
        bound = (
            0.15 * first * np.linalg.norm(start[6:8])
            + 13.81 * dt**2 * steps * (steps + 1) / 2
            + wind
        )
        yield dict(
            seed=b["seed"],
            distance=b["distance"],
            step=t + 1,
            first_depth=first,
            levels="|".join(map(str, sorted(set(k for _, k, _ in hits)))),
            min_remaining=radius,
            horizontal_bound=bound,
            impossible=bound < radius,
            within_limit=t + first <= e.limit,
            via_inferred=any(j[2] for _, _, j in hits),
            max_mass=max(row[0] for part in r["contacts"] for row in part[1:]),
            fine_depth=max(part[0][2] for part in r["contacts"]),
            prior_hit=any(
                s["exact"] or s["centers"] or s["fine"] or s["coarse"] for s in b["records"][:t]
            ),
            same_fine_hit=flags(x)["fine"] or x["exact"] or x["centers"],
            first_fine_hit=fine["records"][0]["fine"],
            delta_v=-cf["dv"],
            delta_q=cf["dq"],
            best_changed=cf["best"],
            action_changed=cf["changed"],
            post=b["event"],
            masked_once=entry["event"],
            masked_all=z["flights"]["neutral"]["event"],
        )


def axes_data(cases):
    labels = []
    ranking = []
    for c, doc in cases.items():
        opt = doc["data"][2]["flights"]["post"]["records"][0]["prior"]
        scores = np.array([v["prob"][2:14] for v in opt])
        event = np.array([r["event"] for r in doc["axes"]])
        win = event == 1
        row = dict(seed=c, group=stream(c), successful_axes=win.sum())
        for j, name in enumerate(AXES):
            labels.append(
                dict(
                    seed=c,
                    axis=name,
                    old=scores[0, j],
                    trained=scores[1, j],
                    event=event[j],
                    steps=len(doc["axes"][j]["log"]),
                )
            )
        for phase, prob in zip(("pre", "post"), scores, strict=True):
            best = int(np.argmax(prob))
            gap = prob[win, None] - prob[None, ~win]
            row[phase + "_axis"] = AXES[best]
            row[phase + "_hit"] = int(win[best])
            row[phase + "_auc"] = np.mean((gap > 0) + 0.5 * (gap == 0)) if gap.size else ""
        ranking.append(row)
    return labels, ranking


def collect(tr, cases, outcomes):
    train = []
    for g, log in zip(TRAIN, tr, strict=True):
        for z in log["episodes"]:
            w = z["window"]
            train.append(
                dict(
                    group=g,
                    seed=z["seed"],
                    distance=z["distance"],
                    steps=len(w["steps"]),
                    event=w["steps"][-1]["reward"],
                    pairs=len(w["pairs"]),
                    nonzero=sum(abs(x["gap"]) > 1e-6 for x in w["pairs"]),
                    updates=len(w["updates"]),
                    visits=z["info"]["after"]["visits"],
                    decisions=len(z["costs"]),
                    max_calls=max(x[0] for x in z["costs"]),
                    max_cpu=max(x[1] for x in z["costs"]),
                )
            )
    stats, pairs, ep, probe, prior, starts = [], [], [], [], [], []
    for k, distance in enumerate(DISTANCES):
        data = [cases[c]["data"][k] for c in TEST]
        groups = [z["flights"] for z in data]
        for a in ARMS:
            stats.append(dict(distance=distance, arm=a, **summary([g[a] for g in groups])))
        for a in (*ARMS, "coast"):
            if a != "post":
                pairs.append(dict(distance=distance, **paired(groups, a)))
        for z in data:
            g = z["flights"]
            seed = g["post"]["seed"]
            baseline = g["fine"]["records"][0]
            current = g["post"]["records"][0]
            nofine = not (baseline["fine"] or baseline["centers"] or baseline["exact"])
            starts.append(
                dict(
                    seed=seed,
                    distance=distance,
                    fine_absent=nofine,
                    fine_selected=baseline["fine"],
                    post_selected_fine=current["fine"],
                    post_strict=current["strict"],
                    post=g["post"]["event"],
                    fine=g["fine"]["event"],
                    neutral=g["neutral"]["event"],
                )
            )
            for hit in probe_row(z):
                hit["action_only"] = outcomes[seed, k, hit["step"] - 1]
                hit["screened"] = (
                    not (hit["same_fine_hit"] or hit["impossible"]) and hit["within_limit"]
                )
                hit["new_beyond"] = (
                    hit["screened"]
                    and not hit["prior_hit"]
                    and hit["first_depth"] > hit["fine_depth"]
                )
                probe.append(hit)
            before, after = g["post"]["records"][0]["prior"]
            prior.append(
                dict(
                    seed=g["post"]["seed"],
                    distance=distance,
                    prior_tv=sum(abs(np.subtract(after["prob"], before["prob"]))) / 2,
                    changed=before["best"] != after["best"],
                    pre_angle=angular(before["mean"]),
                    post_angle=angular(after["mean"]),
                    first_changed=g["post"]["records"][0]["paths"][0][0]
                    != g["pre"]["records"][0]["paths"][0][0],
                )
            )
            for a in ARMS:
                x = g[a]
                ep.append(
                    dict(
                        seed=x["seed"],
                        distance=distance,
                        arm=a,
                        event=x["event"],
                        coast=x["coast"]["event"],
                        **summary([x]),
                    )
                )
    labels, ranks = axes_data(cases)
    return dict(
        summary=stats,
        starts=starts,
        paired=pairs,
        episodes=ep,
        strict=probe,
        prior=prior,
        axes=labels,
        ranking=ranks,
        training=train,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", type=Path, nargs=2, metavar=("FLIGHTS", "AXES"))
    args = parser.parse_args()
    data = load(args.root, *(args.stage or ()))
    if args.stage:
        run_actions(args.root)
    for name, rows in collect(*data, action_results(args.root, data[1])).items():
        table(args.root / (name + ".csv"), rows, bool(args.stage))
        print(name, len(rows))

"""Trace the actual choice after scoring, without modifying a control or its scores."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight197_verify import costs
from benchmarks.flight207_distance import read
from experiments.flight200_run import plan
from experiments.flight207 import ROOT
from experiments.flight207_run import clean, planner, prepare
from experiments.flight207_shadow import shadow
from experiments.hover180 import read as load
from namp import policy


def observe(p, mode, ref, bills):
    # The observer calls the original function once, with its unmodified arguments.
    log = {}
    choose = policy.execution_choice

    def trace(controller, graph, index, scores, best):
        chosen = choose(controller, graph, index, scores, best)
        assert not log
        log.update(
            stalls=controller.stalls,
            anchors=len(controller.branch_anchors),
            blended=graph.rows[index][best].action,
            after=graph.rows[index][chosen].action,
        )
        return chosen

    with patch.object(policy, "execution_choice", trace):
        d, r = plan(p, mode)
    for k in ("action", "q", "v", "contacts", "calls"):
        np.testing.assert_equal(r[k], ref[k])
    costs(r["calls"], r["cpu"])
    bills.append((r["calls"], r["cpu"]))
    log["final"] = d.action
    return d, log


def changed(a, b):
    return int(np.max(np.abs(np.subtract(a, b))) > 1e-6)


def evaluate(root):
    # Main group plus all positive-mask discrepancies not visible in representative Q.
    jobs = defaultdict(list)
    for part in range(1, 9):
        for r in read(root, f"comparisons_{part}"):
            if r["control"] == "zero" and (
                r["group"] == "coarse" or (int(r["command"]) and not int(r["q_changed"]))
            ):
                jobs[int(r["seed"]), r["task"]].append(r)
    prepare(root, ["full"])
    out = []
    bills = []
    for (c, t), g in jobs.items():
        clean()
        p, digest = planner(root, c, t, "full")
        bank = load(root / "trials" / f"{c}.json.gz")[t]
        assert bank["full"]["checkpoint"] == digest
        wanted = {int(r["step"]): r for r in g}
        for i in range(max(wanted) + 1):
            ref = bank["full"]["log"][i]
            if i in wanted:
                _, z = observe(shadow(p), "zero", bank["pairs"][i]["probes"]["zero"], bills)
            d, a = observe(p, "full", ref, bills)
            if i in wanted:
                r = wanted[i]
                assert a["stalls"] == z["stalls"]
                assert changed(a["final"], z["final"]) == int(r["command"])
                out.append(
                    dict(
                        seed=c,
                        task=t,
                        step=i,
                        group=r["group"],
                        stalls=a["stalls"],
                        threshold=p.c.stall_steps,
                        anchors=a["anchors"],
                        zero_anchors=z["anchors"],
                        q_changed=int(r["q_changed"]),
                        best=int(r["best"]),
                        blend_diff=changed(a["blended"], z["blended"]),
                        full_escape=changed(a["blended"], a["after"]),
                        zero_escape=changed(z["blended"], z["after"]),
                        full_check=changed(a["after"], a["final"]),
                        zero_check=changed(z["after"], z["final"]),
                        command=int(r["command"]),
                        win=int(r["win"]),
                        loss=int(r["loss"]),
                    )
                )
            p.execute(d)
            np.testing.assert_equal(p.boundary.env.s, ref["state"])
    print(
        "Selection checks",
        len(out),
        len(bills),
        max(n for n, _ in bills),
        max(s for _, s in bills),
        flush=True,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    result = evaluate(args.root)
    table(args.root / "selection.csv", result, args.write)
    print(
        Counter(
            (
                r["group"],
                r["q_changed"],
                r["blend_diff"],
                r["full_escape"],
                r["zero_escape"],
                r["full_check"],
                r["zero_check"],
                r["command"],
            )
            for r in result
        )
    )

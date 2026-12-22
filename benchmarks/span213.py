"""Matched state replay of R212 coarse-only decisions. No training or rollout scoring."""

import argparse
import csv
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.flight209 import save_table
from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes, shadow
from experiments.flight212 import CAP, GROUPS, LIMIT, ROOT, Frozen, load, make
from experiments.flight212_run import trace
from experiments.hover180 import read
from experiments.hover181_warm import preload
from namp import search
from namp.training import _digest

DEST = ROOT.parent / "span213"


def affected(record, nonroot):
    return record["coarse"] and not record["fine"] and record["moved"] == nonroot


def decision(p):
    # Log bounds on the chain presented to the direction search, before any
    # value backup. Include tracing in the planning time of both variants.
    original = search.choose_direction
    log = []

    def checked(planner, graph, chain):
        credit = original(planner, graph, chain)
        if credit is not None:
            span = search.chain_span(graph, chain)
            bad = sum(
                int(k > 0 and n <= 1 << int(k))
                for n, k in zip(span, credit.direction, strict=True)
            )
            log.append(bad)
            if planner.limit_by_span:
                assert bad == 0
        return credit

    with patch.object(search, "choose_direction", checked):
        d, r = measure(p, "post")
    assert len(log) == len(d.credits) == sum(map(len, r["paths"]))
    assert 0 < r["calls"] <= CAP and 0 < r["cpu"] <= LIMIT
    extras = trace(p, d, "scalar")
    coarse = [entry for levels in r["contacts"] for entry in levels[1:] if entry[0] > 0]
    fine = any(levels[0][0] > 0 for levels in r["contacts"])
    moved = any(not entry[1] for entry in coarse)
    has_tag = any(
        ok and v[3] > 1e-10 for v, ok in zip(p.root_parts[:-1], extras["mask"], strict=True)
    )
    scored = any(
        ok and v[3] > 1e-10 and q > 1e-10
        for v, ok, q in zip(p.root_parts[:-1], extras["mask"], extras["post"], strict=True)
    )
    outcome = (
        "fine"
        if fine
        else "nonroot"
        if moved
        else "root_only"
        if coarse
        else "no_contact"
        if log
        else "no_expansion"
    )
    audit = dict(
        expansions=len(log),
        violations=sum(log),
        outcome=outcome,
        tagged=int(has_tag),
        scored=int(scored),
        executed=int(p.root_parts[-1][3] > 1e-10 and p.final_score > 1e-10),
        calls=r["calls"],
        cpu=r["cpu"],
    )
    return d, r, audit


def replay(episode, base, info, nonroot, *, inspect=None):
    seed, task = episode["seed"], episode["task"]
    assert episode["checkpoint"] == info["state_sha256"]
    p = make(seed, task, "scalar", Frozen)
    assert not p.explore and not p.limit_by_span
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    assert (
        _digest([e.s, e.wind, e.goal, p.boundary.frame.origin, p.boundary.frame.h])
        == episode["env"]
    )
    out = []
    last = max(i for i, s in enumerate(episode["log"]) if affected(s, nonroot))
    for step, s in enumerate(episode["log"][: last + 1]):
        if affected(s, nonroot):
            # Fork before observing the old action. Never commit the alternative.
            q = shadow(p)
            q.limit_by_span = True
            new, observed, data = decision(q)
            if inspect is not None:
                inspect(q, step, observed, data)
            del q
        d, r, prior = decision(p)
        assert list(d.action) == s["action"] and r["calls"] == s["calls"]
        assert r["paths"] == s["paths"] and r["contacts"] == s["contacts"]
        assert np.array_equal(p.root_parts, s["parts"]) and np.array_equal(r["q"], s["post"])
        if affected(s, nonroot):
            assert prior["outcome"] == ("nonroot" if nonroot else "root_only")
            if not nonroot:
                assert not prior["tagged"]
            out.append(
                dict(
                    group=episode["group"],
                    seed=seed,
                    task=task,
                    step=step,
                    old_expansions=prior["expansions"],
                    old_violations=prior["violations"],
                    old_calls=prior["calls"],
                    old_cpu=prior["cpu"],
                    changed=int(new.action != d.action),
                    **data,
                )
            )
        p.execute(d)
        assert np.array_equal(e.s, s["state"])
    return out


def run(group, folder, nonroot=False):
    preload()
    gc.disable()
    base, info = load(ROOT / "scalar" / group, "scalar")
    gc.collect()
    gc.freeze()
    rows = []
    for ep in read(ROOT / "records" / f"trials_{group}_scalar.json.gz"):
        if not any(affected(s, nonroot) for s in ep["log"]):
            continue
        for attempt in range(1, 5):
            gc.collect()
            try:
                part = replay(ep, base, info, nonroot)
                rows.extend(dict(r, attempt=attempt) for r in part)
                print(ep["seed"], ep["task"], len(part), len(rows), flush=True)
                break
            except RuntimeError as err:
                failure = err.args[0]
                if not (isinstance(failure, tuple) and failure[-1] == "cpu") or attempt == 4:
                    raise
                print("cutoff", ep["seed"], ep["task"], attempt, failure, flush=True)
    expected = {"a": 69, "b": 133} if nonroot else {"a": 35, "b": 73}
    assert len(rows) == expected[group]
    folder.mkdir(exist_ok=True, parents=True)
    prefix = "nonroot_" if nonroot else ""
    save_table(folder / f"{prefix}{group}.csv", rows)
    print(group, len(rows), Counter(r["outcome"] for r in rows), flush=True)


def verify(folder):
    expected = {}
    for g in GROUPS:
        for ep in read(ROOT / "records" / f"trials_{g}_scalar.json.gz"):
            for step, s in enumerate(ep["log"]):
                if s["coarse"] and not s["fine"]:
                    expected[g, ep["seed"], ep["task"], step] = s
    sums = []
    for nonroot, prior in ((False, "root_only"), (True, "nonroot")):
        prefix = "nonroot_" if nonroot else ""
        counts = Counter()
        for g in GROUPS:
            with (folder / f"{prefix}{g}.csv").open() as f:
                for r in csv.DictReader(f):
                    assert r["group"] == g
                    s = expected.pop((g, int(r["seed"]), r["task"], int(r["step"])))
                    assert affected(s, nonroot) and int(r["old_calls"]) == s["calls"]
                    assert int(r["old_expansions"]) == sum(map(len, s["paths"]))
                    assert 0 < float(r["cpu"]) <= LIMIT and 0 < float(r["old_cpu"]) <= LIMIT
                    assert 0 < int(r["calls"]) <= CAP and int(r["violations"]) == 0
                    counts["decisions"] += 1
                    counts[r["outcome"]] += 1
                    counts["limited_before"] += int(r["old_violations"]) > 0
                    indices = [
                        i for i, ok in enumerate(s["mask"]) if ok and s["parts"][i][3] > 1e-10
                    ]
                    counts["old_tagged"] += bool(indices)
                    counts["old_scored"] += any(s["post"][i] > 1e-10 for i in indices)
                    old = s["parts"][-1][3] > 1e-10 and s["executed_score"] > 1e-10
                    counts["old_executed"] += old
                    counts["retained"] += bool(int(r["executed"])) and old
                    for k in (
                        "changed",
                        "tagged",
                        "scored",
                        "executed",
                        "old_expansions",
                        "old_violations",
                        "expansions",
                        "violations",
                        "old_calls",
                        "calls",
                    ):
                        counts[k] += int(r[k])
        outcomes = ("root_only", "nonroot", "fine", "no_contact", "no_expansion")
        assert sum(counts[k] for k in outcomes) == counts["decisions"]
        sums.append(
            dict(
                before=prior,
                **{k: counts[k] for k in ("decisions", *outcomes)},
                **{
                    k: counts[k]
                    for k in sorted(counts)
                    if k not in outcomes and k != "decisions"
                },
            )
        )
    assert not expected
    save_table(folder / "summary.csv", sums)
    return sums


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group", choices=(*GROUPS, "check"))
    ap.add_argument("--out", type=Path, default=DEST)
    ap.add_argument("--nonroot", action="store_true")
    args = ap.parse_args()
    if args.group == "check":
        for row in verify(args.out):
            print(row)
    else:
        run(args.group, args.out, args.nonroot)

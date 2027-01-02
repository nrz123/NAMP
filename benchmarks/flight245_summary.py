"""Recompute R245 choices, paired physical outcomes and resource ledgers."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight242_costs as costs
from benchmarks import flight242_summary as prior
from benchmarks import flight243_summary as timed
from benchmarks import flight244_summary as previous
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_recheck import run as retry
from benchmarks.flight240_summary import read
from benchmarks.flight245 import ARMS, COLUMNS, SEEDS, STRESS, cases, flight
from namp.recovery import (
    POST,
    PRIOR,
    backup_index,
    evidence,
    features,
    pick,
    probability,
    shortlist,
)

REFS = (("R243", "R245"), ("R244", "R245"), ("R243", "R244"))
EXTRA = (
    *previous.EXTRA,
    "bypass",
    "backup_calls",
    "tails",
    "available",
    "backup_changes",
    "backup_saves",
)


def check(local, scores, left):
    if not scores:
        assert "recovery" not in local
        return -1
    z = local["recovery"]
    assert 0.085 <= z["scale"] <= 0.255
    assert 0 <= z["calls"] + z["backup_calls"] <= local["calls"]
    rows = {r[0]: r for r in local["routes"]}
    base = {j: features(rows[j], left, z["scale"]) for j in scores}
    prior_p = {j: probability(PRIOR, x) for j, x in base.items()}
    assert prior_p == dict(z["priors"])
    idx = shortlist(scores, prior_p)
    assert idx == z["indices"]
    if prior_p[idx[0]] >= 0.8 or z.get("unpaid"):
        assert not z["reviews"] and not z["calls"] and not z["backup_calls"]
        return -1 if z.get("unpaid") else idx[0]
    assert [r["j"] for r in z["reviews"]] == idx
    extra = 0
    values = {}
    for r in z["reviews"]:
        j, y, gap = r["j"], r["y"], r["gap"]
        assert len(y) == len(gap) == 2 and set(y) <= {-1, 0, 1}
        prob = probability(POST, base[j] + evidence(y, gap))
        assert np.isclose(prob, r["held"], rtol=0, atol=1e-12)
        signs = [i for i in range(2) if y[i] != 1 or gap[i] < 0.12]
        assert [b[0] for b in r["backups"]] == signs
        safe = 0
        for sign, b, e, h, c in r["backups"]:
            assert b == backup_index(j, sign, left) and 0 <= c < left and e in (-1, 0, 1)
            safe += int(e == 1 and h >= 0.12)
            extra += c
        value = prob + (1 - prob) * 0.20 * safe
        assert abs(r["value"] - value) < 1e-12
        values[j] = value
    assert extra == z["backup_calls"]
    winner = pick(values, scores)
    return -1 if winner is None else winner


def without_credit(local):
    rec = local["recovery"]
    held = {r["j"]: r["held"] for r in rec["reviews"]}
    return pick(held, {rec["indices"][0]: 1.0})


def audit_episode(key, cls, arm, rows, details, *, ignore_credit=False, guarded=False):
    if arm != "R245":
        result = previous.audit_episode(key, cls, arm, rows, details)
        return {**result, **{k: 0 for k in EXTRA if k not in result}}
    count = Counter()
    lefts = iter(17 - i for i, r in enumerate(rows, 1) if not r["cut"] and "local" in read(r))

    def verify(local, scores):
        chosen = check(local, scores, next(lefts))
        z = local.get("recovery")
        if z:
            reviews = z["reviews"]
            backups = [t for r in reviews for t in r["backups"]]
            raw = without_credit(local) if reviews else None
            if reviews and ignore_credit:
                chosen = -1 if raw is None else raw
            count.update(
                bypass=int(not reviews and not z.get("unpaid")),
                probes=int(bool(reviews)),
                more_probes=int(len(reviews) == 2),
                probe_calls=z["calls"],
                backup_calls=z["backup_calls"],
                tails=len(backups),
                available=sum(e == 1 and h >= 0.12 for _, _, e, h, _ in backups),
                backup_changes=int(bool(reviews) and chosen != (-1 if raw is None else raw)),
                backup_saves=int(bool(reviews) and raw is None and chosen >= 0),
                vetoes=int(chosen < 0),
                reselected=int(chosen >= 0 and chosen != z["indices"][0]),
            )
        return chosen

    result = timed.audit_episode(key, cls, arm, rows, details, validate=verify)
    assert next(lefts, None) is None
    for i, r in enumerate(rows, 1):
        if r["cut"]:
            continue
        d = read(r)
        if "wind" in d:
            count.update(
                previous.validate_wind(
                    d["wind"],
                    d["timing"],
                    17 - i,
                    check_near=guarded and d.get("guard", {}).get("conflict", False),
                )
            )
    assert count["bypass"] + count["probes"] == result["local_accepted"] + count["vetoes"]
    result.update({k: count[k] for k in EXTRA})
    return result


analyze = partial(prior.analyze, arms=ARMS, refs=REFS, checker=audit_episode)


def audit(primary, out, recheck):
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    episodes, pairs = analyze(primary, keys, out)
    prior.summarize(
        episodes, pairs, out, SEEDS, STRESS, ARMS, REFS, (*prior.FIELDS, *timed.EXTRA, *EXTRA)
    )
    prior.save_traces(primary, out, STRESS)
    affected = interruptions(primary)
    if affected:
        groups = trials(recheck.glob("retry*.csv"), COLUMNS)
        for k, seq in groups.items():
            for a, b in zip(primary[k], seq):
                if a["cut"] or b["cut"]:
                    break
                prior.same_history(a, b)
        analyze(groups, affected, out / "recheck")
    costs.run(
        out,
        arms=ARMS,
        refs=REFS,
        primary=SEEDS,
        stress=STRESS,
        differences=previous.divergences,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--recheck", type=Path)
    ap.add_argument("--retry-root", type=Path)
    args = ap.parse_args()
    data = trials(args.primary.glob("*.csv"), COLUMNS)
    folder = args.recheck or args.output / "recheck"
    if args.retry_root:
        for i in range(2):
            retry(args.retry_root, interruptions(data), folder, i, arms=ARMS, rollout=flight)
    audit(data, args.output, folder)

"""Audit R244 allocation and controller choices before interpreting paired outcomes."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight242_costs as costs
from benchmarks import flight242_summary as prior
from benchmarks import flight243_summary as timed
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_recheck import run as retry
from benchmarks.flight240_summary import read
from benchmarks.flight244 import ARMS, COLUMNS, SEEDS, STRESS, cases, flight
from namp.confidence import duel, local_order
from namp.timed_review import exposure

REFS = (("R243", "R244"), ("R242", "R244"), ("wind", "R244"), ("R242", "R243"))
EXTRA = (
    "probes more_probes probe_calls vetoes reselected duels near rank wind_duels "
    "extended duel_calls adjusted held"
).split()


def samples(batch, shape):
    y, g = map(np.asarray, batch)
    assert y.shape == g.shape == shape and np.isin(y, (-1, 0, 1)).all()
    assert np.isfinite(g).all()
    return y, g


def validate_probe(local, scores):
    if not scores:
        assert "probe" not in local
        return -1
    proof = local["probe"]
    indices = proof["indices"]
    assert indices == local_order(scores)
    assert 0 <= proof["calls"] <= local["calls"]
    wins = Counter()
    safe = Counter()
    n = 0
    for batch in proof["samples"]:
        assert n in (0, 2)
        assert not n or min(safe[j] for j in indices) < 2
        y, g = samples(batch, (len(indices), 2))
        for j, outcomes, gaps in zip(indices, y, g, strict=True):
            for event, gap in zip(outcomes, gaps, strict=True):
                wins[j] += int(event == 1)
                safe[j] += int(event == 1 and gap >= 0.12)
        n += 2
    if not n:
        return -1
    viable = {
        j: scores[j] + (0.18 * wins[j] + 0.12 * safe[j]) / n
        for j in indices
        if wins[j] / n >= 0.5 and safe[j] / n >= 0.25
    }
    return max(viable, key=viable.get, default=-1)


def validate_wind(w, timing, left, *, check_near=True):
    ids = w["indices"]
    assert len(ids) == len(set(ids)) == len(w["roots"])
    scores = [v - exposure(g, m, s, left) for v, g, m, s in timing["rows"]]
    old = ids.index(timing["old"]) if timing["old"] in ids else -1
    d = w.get("duel")
    first = d["initial"] if d else w["choice"]
    expected = duel([scores[i] for i in ids], ids[0], old, timing["new"], w["roots"], first)
    if not check_near and expected and expected[2] == "near":
        expected = None
    if not d:
        assert not expected
        return {}
    a, b = d["pair"]
    assert (a, b, d["reason"]) == expected and w["roots"][a] != w["roots"][b]
    assert 0 <= d["calls"] <= w["calls"] and 1 <= len(d["samples"]) <= 2
    diff = np.asarray(d["first"])
    assert len(diff) == 4 and abs(diff.mean() - (w["scores"][b] - w["scores"][a])) < 1e-10
    paired = []
    for k, batch in enumerate([None, *d["samples"]]):
        if k:
            y, g = samples(batch, (2, 4))
            v = y + 0.25 * np.clip(g, 0, 1)
            diff = v[1] - v[0]
        paired.extend((diff[:2] + diff[2:]) / 2)
        mean = float(np.mean(paired))
        se = float(np.std(paired, ddof=1) / np.sqrt(len(paired)))
        if k == 1 and len(d["samples"]) == 2:
            assert abs(mean - 0.06) <= se
    np.testing.assert_allclose([mean, se], [d["mean"], d["se"]], rtol=0, atol=1e-12)
    assert w["choice"] == (b if mean > 0.06 + se else a)
    return dict(
        duels=1,
        extended=int(len(d["samples"]) == 2),
        duel_calls=d["calls"],
        adjusted=int(w["choice"] != first),
        held=int(w["choice"] == a),
        **{("wind_duels" if d["reason"] == "wind" else d["reason"]): 1},
    )


def audit_episode(key, cls, arm, rows, details):
    result = timed.audit_episode(
        key, cls, arm, rows, details, validate=validate_probe if arm == "R244" else None
    )
    count = Counter()
    for i, r in enumerate(rows, 1):
        if r["cut"]:
            continue
        d = read(r)
        local = d.get("local", {})
        if "probe" in local:
            assert arm == "R244"
            proof = local["probe"]
            j = local["accepted"]
            count.update(
                probes=1,
                more_probes=int(len(proof["samples"]) == 2),
                probe_calls=proof["calls"],
                vetoes=int(j < 0),
                reselected=int(j >= 0 and j != proof["indices"][0]),
            )
        if "wind" in d:
            if arm == "R244":
                count.update(validate_wind(d["wind"], d["timing"], 17 - i))
            else:
                assert "duel" not in d["wind"]
    result.update({k: count[k] for k in EXTRA})
    if arm == "R244":
        assert count["probes"] == result["local_accepted"] + count["vetoes"]
    return result


analyze = partial(prior.analyze, arms=ARMS, refs=REFS, checker=audit_episode)


def divergences(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    for r in costs.read(folder, "pairs"):
        if int(r["cut"]) or not int(r["action_step"]):
            continue
        key = r["scene"], int(r["seed"]), r["task"]
        index = int(r["action_step"]) - 1
        left, right = (data[(*key, a)][index] for a in (r["reference"], r["comparison"]))
        d = read(right)
        local = d.get("local", {})
        probe = local.get("probe") or local.get("recovery", {})
        w = d.get("wind", {})
        u = w.get("duel", {})
        yield dict(
            **r,
            old_full=left["full"],
            new_full=right["full"],
            local=local.get("reason", ""),
            accepted=int(local.get("accepted", -1) >= 0),
            changed_ranking=int(d.get("timing", {}).get("changed", False)),
            veto=int(bool(probe) and local["accepted"] < 0),
            local_change=int(
                bool(probe)
                and local["accepted"] >= 0
                and local["accepted"] != probe["indices"][0]
            ),
            duel=u.get("reason", ""),
            adjusted=int(bool(u) and u["initial"] != w["choice"]),
        )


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
    costs.run(out, arms=ARMS, refs=REFS, primary=SEEDS, stress=STRESS, differences=divergences)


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

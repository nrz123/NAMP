"""Recompute R243 scores, replay physics and audit matched gains and costs."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

from benchmarks import flight242_costs as costs
from benchmarks import flight242_summary as prior
from benchmarks.flight238_summary import trials
from benchmarks.flight240_recheck import cases as interruptions
from benchmarks.flight240_recheck import run as retry
from benchmarks.flight240_summary import action, read
from benchmarks.flight243 import ARMS, COLUMNS, SEEDS, STRESS, cases, flight
from namp.timed_review import exposure

REFS = (("R242", "R243"), ("reach", "R243"), ("wind", "R243"))
EXTRA = (
    "warnings local_attempts local_calls local_accepted warning_accepted rejected_accepted "
    "timed_pools reranked_hits changed_root improved_spare reduced_spare"
).split()


def check_local(r, left, local, preview, *, validate=None):
    assert local["reason"] in ("warning", "no_hit", "tight")
    assert (local["reason"] == "warning") == bool(preview)
    if preview:
        assert preview["alert"] and preview["at"] >= 4 and preview["gap"] is not None
    assert 0 <= local["calls"] <= int(r["screen_calls"]) - preview.get("calls", 0)
    assert 0 < local["decay"] <= 1
    scores, roots = {}, {}
    for j, g, m, spare, slack, u in local["routes"]:
        assert 0 <= j < 5 and 0 <= spare < left and j not in roots
        assert 0 <= m <= 1 and g > 0
        roots[j] = u
        if g >= 0.12 and slack > 0 and (spare or m >= 0.35):
            scores[j] = (
                local["decay"] ** (left - spare) * (0.8 + 0.2 * m)
                + 0.30 * g
                - exposure(g, m, spare, left)
            )
    j = local["accepted"]
    if validate:
        assert j == validate(local, scores)
    else:
        assert j == max(scores, key=scores.get, default=-1)
    assert int(r["full"]) == int(j < 0)
    if j >= 0:
        assert roots[j] == action(r) and r["screen_hits"] == r["proposed"] == "1"
    return j >= 0


def check_scores(d, left):
    rows = d["rows"]
    assert all(0 <= spare < left and 0 <= m <= 1 for v, g, m, spare in rows)
    best = [v - exposure(g, m, spare, left) for v, g, m, spare in rows]
    a, b = d["old"], d["new"]
    assert a == max(range(len(rows)), key=lambda j: rows[j][0])
    assert b == max(range(len(rows)), key=best.__getitem__)
    assert not d["changed"] or a != b
    change = rows[b][-1] - rows[a][-1]
    return dict(
        timed_pools=1,
        reranked_hits=int(a != b),
        changed_root=int(d["changed"]),
        improved_spare=int(change > 0),
        reduced_spare=int(change < 0),
    )


def audit_episode(key, cls, arm, rows, details, *, validate=None):
    count = Counter()
    last, seen = -3, False
    for i, r in enumerate(rows, 1):
        if r["cut"]:
            continue
        d = read(r)
        preview = d.get("preview", {})
        count.update(warnings=int(bool(preview.get("alert"))))
        if "local" in d:
            assert arm in ("R243", "R244", "R245") and i - last >= 3 and i <= 13
            assert preview or seen
            local = d["local"]
            if check_local(r, 17 - i, local, preview, validate=validate):
                last = i
                count.update(local_accepted=1)
                count["warning_accepted" if preview else "rejected_accepted"] += 1
            count.update(local_attempts=1, local_calls=local["calls"])
        if "timing" in d:
            assert arm in ("R243", "R244", "R245") and r["full"] == "1"
            count.update(check_scores(d["timing"], 17 - i))
        seen |= bool(int(r["full"]))
    result = prior.audit_episode(key, cls, arm, rows, details)
    result.update({k: count[k] for k in EXTRA})
    assert result["warnings"] == result["alerts"] + result["warning_accepted"]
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
        yield dict(
            **r,
            old_full=left["full"],
            new_full=right["full"],
            warning=int(prior.alert(right)),
            local=local.get("reason", ""),
            accepted=int(local.get("accepted", -1) >= 0),
            changed_ranking=int(d.get("timing", {}).get("changed", False)),
            wind_choice=d.get("wind", {}).get("choice", ""),
        )


def audit(primary, out, recheck):
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    episodes, pairs = analyze(primary, keys, out)
    prior.summarize(episodes, pairs, out, SEEDS, STRESS, ARMS, REFS, (*prior.FIELDS, *EXTRA))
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

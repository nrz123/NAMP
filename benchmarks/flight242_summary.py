"""Audit R242 on physical replay. Count changes before the first differing action."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239_summary import EVENTS, contrast
from benchmarks.flight240_summary import action, episode, read
from benchmarks.flight241_summary import evidence
from benchmarks.flight242 import ARMS, COLUMNS, SEEDS, STRESS, TIMING, cases

REFS = (("reach", "R242"), ("wind", "R242"), ("rebuild", "R242"), ("reach", "rebuild"))
FIELDS = (
    *TIMING,
    *"""executed calls over150ms full fine_goal coarse_goal locked adopted
wind_checks wind_changes wind_calls target_calls previews preview_calls alerts switched
regional reranked guided guided_hits guided_used changed_used saved_screen added_calls
face_calls coarse_graphs full_calls full_cpu_us full_over150 prior_lost incomplete_choice""".split(),
)


def same_history(a, b, exclude=()):
    for k in COLUMNS:
        if k not in ("cpu", "audit", *exclude):
            assert a[k] == b[k], (k, a[k], b[k])
    u, v = read(a), read(b)
    u.pop("engine", None)
    v.pop("engine", None)
    assert u == v


def alert(row):
    return read(row).get("preview", {}).get("alert", False)


def audit_episode(key, cls, arm, rows, details):
    counters = Counter()
    legacy = []
    prev = -3
    for i, r in enumerate(rows, 1):
        if r["cut"]:
            legacy.append(dict(r, arm="joint"))
            continue
        d = read(r)
        active = arm in ("R242", "rebuild", "R243", "R244", "R245")
        full = int(r["full"])
        assert ("engine" in d) == bool(full)
        if full:
            eng = d["engine"]
            assert (
                len(eng) == len(TIMING)
                and min(eng) >= 0
                and eng[0] <= 1e9 * (float(r["cpu"]) + 1e-5)
            )
            if arm not in ("R242", "R243", "R244", "R245"):
                assert not any(eng[1:])
            counters.update(dict(zip(TIMING, eng)))
            counters.update(
                full_cpu_us=round(1e6 * float(r["cpu"])),
                full_calls=int(r["calls"]),
                full_over150=int(float(r["cpu"]) > 0.15),
            )
        counters.update(
            {
                k: int(r[k])
                for k in ("face_calls", "coarse_graphs", "prior_lost", "incomplete_choice")
            }
        )
        if "entry" in d:
            evidence("reach", d)
        preview = d.get("preview", {})
        resolved = (
            arm in ("R243", "R244", "R245") and d.get("local", {}).get("accepted", -1) >= 0
        )
        escalated = int(alert(r) and not resolved)
        if preview:
            assert active and 3 <= preview["depth"] <= 5
            assert 0 < preview["at"] <= preview["depth"]
            assert alert(r) == (preview["slack"] <= 0)
            assert full == escalated and i - prev >= 3
            if escalated:
                prev = i
            elif not resolved:
                assert preview["first"] == action(r) and int(r[preview["mode"]])
            assert 0 <= preview["calls"] <= int(r["screen_calls"])
            counters.update(
                previews=1,
                alerts=escalated,
                preview_calls=preview["calls"],
                switched=int(action(r) != preview["first"]),
            )
        added = d.get("additional", {})
        j = added.get("adopted", -1)
        extra = added.get("calls", 0)
        regional = d.get("regional", {})
        if regional:
            assert active and full and 0 <= regional["index"] < regional["choices"]
            assert abs(regional["adjustment"]) <= 0.1500001 and np.isfinite(d["root_q"])
            counters.update(regional=1, reranked=int(regional["index"] != 0))
        if added:
            paths = added["routes"]
            assert active and full and -1 <= j < len(paths) <= 3
            assert 0 <= extra <= int(r["repair_calls"])
            assert extra + d.get("cost", 0) + d.get("wind", {}).get("calls", 0) <= int(
                r["repair_calls"]
            )
            values = [a for a in paths if a[0] == "value"]
            if values:
                assert len(values) == 2 and values[0][1] == values[1][1]
                assert (values[0][1] != regional["initial"]) == (regional["index"] != 0)
            for src, first, length, hit in paths:
                assert src in ("screen", "value") and 0 <= length <= 17 - i and hit in (0, 1)
                if src == "screen":
                    assert escalated and first == preview["first"]
            if j >= 0:
                src, first, _, hit = paths[j]
                assert hit and first == action(r) and r["repair_selected"] == "1"
                assert d.get("adopted", -1) < 0 and r["witness_decisions"] == "1"
                counters.update(
                    guided_used=int(src == "value"),
                    saved_screen=int(src == "screen"),
                    changed_used=int(src == "value" and regional["index"] != 0),
                )
            counters.update(
                guided=len(values), guided_hits=sum(a[3] for a in values), added_calls=extra
            )
        if escalated or regional:
            details.append(
                dict(
                    scene=key[0],
                    seed=key[1],
                    task=key[2],
                    arm=arm,
                    step=i,
                    alert=escalated,
                    at=preview.get("at", ""),
                    gap=preview.get("gap", ""),
                    slack=preview.get("slack", ""),
                    switched=int(escalated and action(r) != preview["first"]),
                    regional=int(bool(regional)),
                    rank=regional.get("index", ""),
                    adjustment=regional.get("adjustment", ""),
                    selected=added["routes"][j][0] if j >= 0 else "",
                    calls=extra,
                )
            )
        # Delegate R240 route and wind checks. Extra verified winners have
        # their own ledger above. The original costs are never subtracted.
        legacy.append(
            dict(
                r,
                arm="wind" if arm == "wind" else "joint",
                audit=r["audit"] if full else "",
                escalated=escalated,
                preview_calls=preview.get("calls", 0),
                repair_selected=str(int(r["repair_selected"]) - int(j >= 0)),
            )
        )
    result = episode(key, cls, arm, legacy, [])
    result.update({k: counters[k] for k in FIELDS if k not in result})
    assert result["full"] <= result["executed"]
    return result


def compare(key, a, b, seq, results):
    one, two = seq[a], seq[b]
    x, y = results[a]["outcome"], results[b]["outcome"]
    cut = int(any(v in ("cpu", "calls") for v in (x, y)))
    change = feedback = early = advanced = 0
    before = after = ""
    for i, (left, r) in enumerate(zip(one, two), 1):
        if left["cut"] or r["cut"]:
            break
        if a == "rebuild":
            same_history(left, r, ("arm",))
        if not early and alert(r):
            early = i
        if not advanced and alert(r) and r["full"] == "1" and left["full"] == "0":
            advanced = i
        if not feedback and left["policy"] != r["policy"]:
            feedback = i
        if action(left) != action(r):
            change = i
            before, after = left["action"], r["action"]
            break
    if not change and not cut:
        assert x == y and len(one) == len(two)
    return dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        reference=a,
        comparison=b,
        before=x,
        after=y,
        cut=cut,
        gain=int(y == "success") - int(x == "success"),
        action_step=change,
        policy_step=feedback,
        first_alert=early,
        earlier_search=advanced,
        lead=len(one) - change + 1 if change and x == "post" else 0,
        alert_lead=len(one) - advanced + 1 if advanced and x == "post" else 0,
        old_action=before,
        new_action=after,
    )


def analyze(groups, keys, out, *, arms=ARMS, refs=REFS, checker=audit_episode):
    designs = dict(courses())
    assert set(groups) == {(*k, a) for k in keys for a in arms}
    episodes, pairs, details = [], [], []
    for key in keys:
        scene, seed, task = key
        cls = designs[scene]
        if scene.endswith("-1"):
            check_pair(cls, designs[scene[:-2] + "+1"], seed, task)
        if scene.startswith("gust"):
            quiet = designs["slot" + scene[-2:]](seed, task)
            strong = cls(seed, task)
            for attr in ("s", "goal", "centers"):
                np.testing.assert_array_equal(getattr(quiet, attr), getattr(strong, attr))
            np.testing.assert_array_equal(3 * quiet.wind, strong.wind)
        seq = {a: groups[(*key, a)] for a in arms}
        results = {a: checker(key, cls, a, seq[a], details) for a in arms}
        episodes.extend(results.values())
        pairs.extend(compare(key, a, b, seq, results) for a, b in refs)
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in (("episodes", episodes), ("pairs", pairs), ("decisions", details)):
        if rows:
            write(out / (k + ".csv"), rows)
    return episodes, pairs


def audit(paths, out):
    data = trials(paths, COLUMNS)
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    episodes, pairs = analyze(data, keys, out)
    summarize(episodes, pairs, out, SEEDS, STRESS, ARMS, REFS, FIELDS)
    save_traces(data, out, STRESS)


def summarize(episodes, pairs, out, primary, stress, arms, refs, fields):
    summary, changes = [], []
    for scope, seeds, course in [
        ("primary", primary, ""),
        ("replication", stress, ""),
        *((k, primary, k) for k in ("bank", "window", "slot", "gust")),
    ]:

        def inside(r):
            return r["seed"] in seeds and r["scene"].startswith(course)

        for arm in arms:
            part = [r for r in episodes if inside(r) and r["arm"] == arm]
            counts = Counter(
                r["outcome"] + ("_cut" if r["outcome"] in ("cpu", "calls") else "")
                for r in part
            )
            summary.append(
                dict(
                    scope=scope,
                    arm=arm,
                    n=len(part),
                    **{e: counts[e] for e in EVENTS},
                    cpu=round(sum(r["cpu"] for r in part), 6),
                    max_error=max(r["error"] for r in part),
                    **{k: sum(r[k] for r in part) for k in fields},
                )
            )
        for a, b in refs:
            part = [
                r for r in pairs if inside(r) and (r["reference"], r["comparison"]) == (a, b)
            ]
            clean = [r for r in part if not r["cut"]]
            changes.append(
                dict(
                    contrast(
                        scope, [dict(r, checks=0, repicked=0, retargeted=0) for r in part]
                    ),
                    earlier=sum(r["earlier_search"] > 0 for r in clean),
                    post=sum(r["before"] == "post" for r in clean),
                    post_early=sum(r["alert_lead"] >= 3 for r in clean),
                    post_early_won=sum(
                        r["alert_lead"] >= 3 and r["after"] == "success" for r in clean
                    ),
                    changed_early=sum(r["lead"] >= 3 for r in clean),
                    changed_early_won=sum(
                        r["lead"] >= 3 and r["after"] == "success" for r in clean
                    ),
                    post_won=sum(
                        r["before"] == "post" and r["after"] == "success" for r in clean
                    ),
                    new_post=sum(
                        r["before"] == "success" and r["after"] == "post" for r in clean
                    ),
                )
            )
            for k in ("checks", "repicked", "retargeted"):
                del changes[-1][k]
    write(out / "summary.csv", summary)
    write(out / "contrasts.csv", changes)


def save_traces(data, out, stress):
    traces = defaultdict(list)
    for (scene, s, t, a), seq in sorted(data.items()):
        traces[("stress_" if s in stress else "") + scene + "_" + a].extend(seq)
    (out / "traces").mkdir(exist_ok=True)
    for k, seq in traces.items():
        write(out / "traces" / (k + ".csv"), seq)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    audit(args.paths, args.output)

"""Verify fine-only timing against recorded coordinates, independently of live gates."""

from collections import Counter
from multiprocessing import get_context
from unittest.mock import patch

from benchmarks import flight201_cases as old
from experiments.flight197 import CONFIG, DISTANCES
from experiments.flight202 import ALL, PRE, TEST
from experiments.flight202_run import protocol
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _digest

original_audit = old.audit_passes
verify_flight = old.verify


def expected(mode, layers):
    """Expected number of expansions for each pass with no look-ahead."""
    cap = CONFIG.max_scales - 1
    distinct = set()
    previous = False
    for row in layers:
        fine = row[0]
        distinct.update(map(tuple, fine))
        if mode == "k1":
            depth = next((i for i, s in enumerate(row[:cap]) if s), cap)
        elif mode == "fine":
            depth = 0
        else:
            enough = {
                "fixed": False,
                "fine_first": bool(fine),
                "consecutive": previous and bool(fine),
                "distinct2": len(distinct) >= 2,
                "distinct3": len(distinct) >= 3,
            }
            depth = 0 if enough[mode] else cap
        yield depth
        previous = bool(fine)


def audit(r, mode):
    cap = CONFIG.max_scales - 1
    depth = list(expected(mode, r["hits"]))
    assert depth == list(map(len, r["paths"]))
    if mode in ("fixed", "fine", "k1"):
        return original_audit(r, mode)
    # The other modes either stop at the fine level or build all three coarse levels.
    assert all(d in (0, cap) for d in depth)
    assert depth.count(0) == r["stops"] == r["fine_stops"]
    assert sum(depth) == r["credits"] and len(depth) == len(r["v"]) in (3, 4)
    counts = Counter()
    for d, points, events, nodes in zip(
        depth, r["hits"], r["contacts"], r["nodes"], strict=True
    ):
        assert d + 1 == len(points) == len(nodes) == len(events)
        coords = set()
        for group, contact in zip(points, events, strict=True):
            pts = set(map(tuple, group))
            assert len(pts) == len(group) and all(len(key) == 12 for key in pts)
            assert bool(pts) == (contact[0] > 0)
            counts["repeated"] += len(coords & pts)
            counts["positive_points"] += len(pts)
            coords.update(pts)
        counts["passes"] += 1
        counts["expansions"] += d
        counts[f"depth{d}"] += 1
        counts["stops"] += d == 0
        counts["fine_stops"] += d == 0
        counts["stop_root"] += d == 0 and events[0][1]
        counts["nodes"] += sum(nodes)
        counts["fine_nodes"] += nodes[0]
        counts["fine_hit"] += bool(points[0])
        counts["single_fine"] += len(points[0]) == 1
        counts["multi_fine"] += len(points[0]) >= 2
        counts["additional"] += not points[0] and any(
            row[0] and not row[1] for row in events[1:]
        )
    counts["without_coarse"] = int(not any(depth))
    counts["resume"] = int(any(x == 0 and y > 0 for x, y in zip(depth, depth[1:])))
    return counts


def timing(r, mode):
    counts = Counter()
    if mode == "fine":
        return counts
    stopped = [i for i, p in enumerate(r["paths"]) if len(p) < CONFIG.max_scales - 1]
    if stopped:
        start = stopped[0]
        counts["triggered"] = 1
        counts[f"first_stop_{start + 1}"] = 1
        counts["last_only"] = int(start == len(r["paths"]) - 1)
        counts["trigger_coarse"] = int(bool(r["paths"][start]))
        counts["after_miss"] = sum(not r["hits"][i][0] and not r["paths"][i] for i in stopped)
        if start:
            prior = r["hits"][start - 1][0]
            counts["same_as_previous"] = int(bool(prior and prior == r["hits"][start][0]))
    return counts


EXTRA = (
    "triggered",
    "first_stop_1",
    "first_stop_2",
    "first_stop_3",
    "first_stop_4",
    "last_only",
    "trigger_coarse",
    "after_miss",
    "same_as_previous",
)


def verify(c, k, arm, data, base, digest):
    row = verify_flight(c, k, arm, data, base, digest)
    mode = arm.removeprefix("trained_")
    counts = Counter()
    for r in data["log"]:
        counts.update(timing(r, mode))
    row.update({key: counts[key] for key in EXTRA})
    if mode in ("distinct2", "distinct3"):
        assert not row["resume"]
    if mode == "consecutive":
        assert not (row["first_stop_1"] or row["after_miss"])
    return row


def cases(root, stage, workers):
    with protocol() as run:
        banks = {(stream(c), arm): run.bank(root, c, arm) for c in TEST[:2] for arm in ALL}
    digest = {p: _digest(read(p)) for p in set(banks.values())}
    digests = {key: digest[path] for key, path in banks.items()}
    jobs = [(root, stage, c, digests) for c in TEST]
    # Keep R201's whole-trajectory integration, path replay, cost checks and schema.
    with patch.multiple(old, ALL=ALL, PRE=PRE, audit_passes=audit, verify=verify):
        with get_context("fork").Pool(workers) as pool:
            rows = [r for group in pool.imap(old.case, jobs) for r in group]
    assert len(rows) == len(TEST) * len(DISTANCES) * len(ALL)
    return rows

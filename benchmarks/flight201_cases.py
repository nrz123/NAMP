"""Recompute every stopping decision from layer coordinates. Replay in MuJoCo."""

from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import along, cell
from experiments.flight197 import CONFIG, DISTANCES, Flight
from experiments.flight197_run import flags
from experiments.flight201 import LIMITS
from experiments.flight201_run import ALL, PRE
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from namp.training import _save


def audit_passes(r, mode):
    limit = LIMITS.get(mode)
    cap = 0 if mode == "fine" else CONFIG.max_scales - 1
    assert len(r["paths"]) == len(r["v"]) in (3, 4)
    total = Counter()
    for path, part, hits, nodes in zip(
        r["paths"], r["contacts"], r["hits"], r["nodes"], strict=True
    ):
        depth = len(path)
        assert depth + 1 == len(part) == len(hits) == len(nodes) <= cap + 1
        seen = set()
        for j, points in enumerate(hits):
            assert bool(points) == (part[j][0] > 0)
            coords = {tuple(p) for p in points}
            assert len(coords) == len(points) and all(len(p) == 12 for p in coords)
            total["repeated"] += len(seen & coords)
            total["positive_points"] += len(coords)
            seen.update(coords)
            if j < cap:
                stop = bool(limit and len(seen) >= limit)
                assert stop == (j == depth)
                total["stops"] += stop
                total["stop_root"] += stop and part[j][1]
                total["fine_stops"] += stop and j == 0
        total["passes"] += 1
        total["expansions"] += depth
        total[f"depth{depth}"] += 1
        total["nodes"] += sum(nodes)
        total["fine_nodes"] += nodes[0]
        total["fine_hit"] += bool(hits[0])
        total["single_fine"] += len(hits[0]) == 1
        total["multi_fine"] += len(hits[0]) >= 2
        total["additional"] += not hits[0] and any(
            x and not part[i][1] for i, x in enumerate(hits) if i
        )
    assert total["stops"] == r["stops"] and total["fine_stops"] == r["fine_stops"]
    assert total["expansions"] == r["credits"]
    total["without_coarse"] += not r["credits"]
    total["resume"] += any(
        not path and any(r["paths"][i + 1 :]) for i, path in enumerate(r["paths"])
    )
    return total


def horizons(e, frame, data):
    r = data["log"][0]
    out = {}
    measurements = []
    for i, levels in enumerate(data["initial"]):
        assert len(levels) == 1 + len(r["paths"][i])
        vals = []
        for j, path in enumerate(levels):
            assert path["exp"][1:] == r["paths"][i][:j]
            assert tuple(path["root"]) == cell(frame, path["exp"], e.s)
            assert path["positive"] == r["contacts"][i][j][0]
            assert (path["root_code"] == 1) == r["contacts"][i][j][1]
            vals.append(
                [
                    len(path["modal"]),
                    along(e, frame, path, wind=False)["one"],
                    along(e, frame, path, wind=True)["one"],
                ]
            )
        measurements.append(np.array(vals))
    assert len(measurements) == len(r["paths"])
    for name, vals in (("first", measurements[0]), ("last", measurements[-1])):
        for j, metric in enumerate(("depth", "still", "wind")):
            x = vals[:, j]
            out[f"{name}_{metric}"] = int(max(x))
            if metric == "wind":
                out[f"{name}_fine"] = int(x[0])
                out[f"{name}_top"] = int(x[-1])
                out[f"{name}_longer"] = int(max(x) > x[0])
    out["best_wind"] = int(max(max(z[:, 2]) for z in measurements))
    return out


KEYS = (
    "passes",
    "expansions",
    "depth0",
    "depth1",
    "depth2",
    "depth3",
    "stops",
    "stop_root",
    "fine_stops",
    "without_coarse",
    "resume",
    "nodes",
    "fine_nodes",
    "positive_points",
    "repeated",
    "fine_hit",
    "single_fine",
    "multi_fine",
    "additional",
    "extra",
    "strict",
    "fine",
    "coarse",
    "sources",
)


def verify(c, k, arm, data, base, digest):
    assert (c, k, arm, digest) == (data["seed"], data["k"], data["arm"], data["checkpoint"])
    assert data["frame"] == base["frame"]
    assert data["initial"][0][0] == base["initial"][0][0]
    costs(*data["cost"])
    e = Flight(c, DISTANCES[k])
    log = data["log"]
    first = log[0]
    assert data["cost"][0] == first["calls"]
    assert first["hits"][0][0] == base["log"][0]["hits"][0][0]
    if arm in PRE:
        n = len(data["initial"][0])
        assert data["initial"][0] == base["initial"][0][:n]
    metrics = horizons(e, FineFrame(*data["frame"]), data)
    counts = Counter()
    mode = arm.removeprefix("trained_")
    for r in log:
        assert not e.event(e.s) and e.steps < e.limit and np.max(np.abs(r["action"])) <= 1
        costs(r["calls"], r["cpu"])
        assert r["calls"] >= 17 * r["sources"] + (57 if e.steps == 0 else 0)
        assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
        counts.update(audit_passes(r, mode))
        counts.update(flags(r))
        counts["sources"] += r["sources"]
        e.step(r["action"])
        np.testing.assert_array_equal(e.s, r["state"])
    assert e.event(e.s) or e.steps == e.limit
    assert e.event(e.s) == data["event"]
    return dict(
        seed=c,
        distance=DISTANCES[k],
        group=stream(c),
        arm=arm,
        event=data["event"],
        start=len(first["hits"][0][0]),
        start_extra=int(flags(first)["extra"]),
        start_strict=int(flags(first)["strict"]),
        decisions=len(log),
        **{key: counts[key] for key in KEYS},
        **metrics,
        calls=sum(r["calls"] for r in log),
        cpu=sum(r["cpu"] for r in log),
        max_calls=max(r["calls"] for r in log),
        max_cpu=max(r["cpu"] for r in log),
        audit_calls=data["cost"][0],
        audit_cpu=data["cost"][1],
    )


def case(job):
    root, folder, c, digests = job
    path = root / f"{c}.json.gz"
    if folder:
        episodes = [
            {arm: read(folder / f"{c}_{k}_{arm}.json.gz") for arm in ALL} for k in range(3)
        ]
    else:
        episodes = read(path)
    rows = []
    assert len(episodes) == len(DISTANCES)
    for k, trial in enumerate(episodes):
        assert set(trial) == set(ALL)
        for arm in ALL:
            data = trial[arm]
            row = verify(c, k, arm, data, trial["fixed"], digests[stream(c), arm])
            row["start_fine_only"] = int(flags(trial["fine"]["log"][0])["fine"])
            ref = trial["trained_fixed" if arm not in PRE else "fixed"]["log"][0]
            first = data["log"][0]
            row["start_action_changed"] = int(
                np.max(np.abs(np.subtract(first["action"], ref["action"]))) > 1.0e-6
            )
            row["start_best_changed"] = int(np.argmax(first["q"]) != np.argmax(ref["q"]))
            rows.append(row)
    if folder:
        _save(path, episodes)
    return rows


def verify_all(root, folder, workers):
    from multiprocessing import get_context

    from experiments.flight201 import TEST
    from experiments.flight201_run import bank
    from namp.training import _digest

    files = {(stream(c), arm): bank(root, c, arm) for c in TEST[:2] for arm in ALL}
    hashes = {p: _digest(read(p)) for p in set(files.values())}
    digests = {key: hashes[p] for key, p in files.items()}
    jobs = [(root, folder, c, digests) for c in TEST]
    with get_context("fork").Pool(workers) as pool:
        return [r for result in pool.imap(case, jobs) for r in result]

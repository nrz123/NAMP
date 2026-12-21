"""Pack, verify and re-integrate the held-out R198 traces."""

import csv
from collections import Counter

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight198_motion import paired_axis, physical, verify_goals
from experiments.flight197 import TEST as HISTORY
from experiments.flight197_axes import AXES
from experiments.flight198 import ARMS, CONFIG, DISTANCES, PARENT, TEST, read
from experiments.flight198_run import DIRECTIONS
from namp.coordinates import FineFrame
from namp.training import _save


def staged(folder, c, k):
    prefix = f"{c}_{k}_"
    flights = {arm: read(folder / (prefix + arm + ".json.gz")) for arm in (*ARMS, *DIRECTIONS)}
    probes = {}
    for arm in ARMS:
        probes[arm] = (
            read(folder / (prefix + arm + "_goals.json.gz"))
            if any(s["strict"] for s in flights[arm]["log"])
            else []
        )
    return dict(flights=flights, paths=read(folder / (prefix + "paths.json.gz")), probes=probes)


def prior_goals(root, folder):
    with (PARENT / "strict.csv").open() as f:
        keys = {
            (int(r["seed"]), DISTANCES.index(float(r["distance"])), int(r["step"]) - 1): r
            for r in csv.DictReader(f)
        }
    path = root / "history.json.gz"
    if folder:
        old = {
            f"{c}_{k}": read(folder / f"{c}_{k}_parent_goals.json.gz")
            for c, k in sorted({i[:2] for i in keys})
        }
        _save(path, old)
    else:
        old = read(path)
    rows = []
    for tag, probes in old.items():
        c, k = map(int, tag.split("_"))
        assert c in HISTORY and c not in TEST
        z = read(PARENT / f"{c}.json.gz")["data"][k]["flights"]["post"]
        _, states = physical(c, k, [r["action"] for r in z["records"]])
        frame = FineFrame(z["h"], z["origin"])
        for x in probes:
            costs(*x["cost"])
        for row in verify_goals(c, k, "R197", states, frame, probes):
            key = c, k, row["step"] - 1
            r = keys.pop(key)
            assert int(r["first_depth"]) == row["depth"]
            rows.append(dict(**row, screened=r["screened"]))
    assert not keys
    return rows


def summary(arm, z):
    logs = z["log"]
    flags = ("fine", "coarse", "strict", "root")
    return dict(
        seed=z["seed"],
        distance=DISTANCES[z["k"]],
        arm=arm,
        event=z["event"],
        steps=len(logs),
        **{k: sum(r[k] for r in logs) for k in flags},
        **{"initial_" + k: int(logs[0][k]) for k in flags},
        nodes=z["nodes"],
        **{k: sum(r[k] for r in logs) for k in ("calls", "cpu")},
        max_calls=max(r["calls"] for r in logs),
        max_cpu=max(r["cpu"] for r in logs),
    )


def rank(c, k, g):
    # All networks see the same start. Targets come from parent continuations only.
    labels = np.array([g[a]["event"] == 1 for a in DIRECTIONS])
    p0 = np.array(g["parent"]["first"]["prior"])
    for arm in ARMS:
        prob = np.array(g[arm]["first"]["prior"])
        assert len(prob) == 28 and np.isclose(prob.sum(), 1)
        vals = prob[2:14]
        gaps = vals[labels, None] - vals[None, ~labels]
        yield dict(
            seed=c,
            distance=DISTANCES[k],
            arm=arm,
            successful_axes=int(labels.sum()),
            first=AXES[int(vals.argmax())],
            predicted_success=int(labels[vals.argmax()]),
            auc=np.mean((gaps > 0) + 0.5 * (gaps == 0)) if gaps.size else "",
            tv=np.abs(prob - p0).sum() / 2,
            changed=prob.argmax() != p0.argmax(),
            direction_changed=g[arm]["first"]["path"][0] != g["parent"]["first"]["path"][0],
        )


def case(job):
    root, folder, c = job
    path = root / f"{c}.json.gz"
    trial = [staged(folder, c, k) for k in range(3)] if folder else read(path)
    assert len(trial) == 3
    episodes = []
    motion = []
    goals = []
    ranks = []
    for k, data in enumerate(trial):
        g = data["flights"]
        paths = data["paths"]
        base = g["parent"]
        assert set(g) == set((*ARMS, *DIRECTIONS)) and set(paths) == set(
            ("parent", *DIRECTIONS)
        )
        for arm in (*ARMS, *DIRECTIONS):
            z = g[arm]
            assert (z["seed"], z["k"], z["arm"]) == (c, k, arm)
            assert z["frame"] == base["frame"]
            log = z["log"]
            env, states = physical(c, k, [s["action"] for s in log])
            assert len(log) == env.steps == z["steps"] and env.event(env.s) == z["event"]
            assert np.array_equal(states[-1], z["end"])
            for r in log:
                costs(r["calls"], r["cpu"])
                assert np.max(np.abs(r["action"])) <= 1 and 3 <= r["iters"] <= 4
                assert not r["strict"] or r["coarse"] and not r["fine"] and not r["root"]
            assert sum(r["calls"] for r in log) == z["oracle"] + CONFIG.warmup + 17
            assert sum(r["iters"] for r in log) == z["iterations"]
            assert z["first"]["contacts"][0][0] == base["first"]["contacts"][0][0]
            if arm in paths:
                costs(*paths[arm]["cost"])
                assert z["first"]["prior"] == base["first"]["prior"]
            if arm in DIRECTIONS:
                assert (
                    z["first"]["path"][0]
                    == np.eye(12, dtype=int)[DIRECTIONS.index(arm)].tolist()
                )
            else:
                probes = data["probes"][arm]
                assert [p["step"] for p in probes] == [
                    i for i, r in enumerate(log) if r["strict"]
                ]
                for probe in probes:
                    costs(*probe["cost"])
                for row in verify_goals(c, k, arm, states, FineFrame(*z["frame"]), probes):
                    goals.append(dict(**row, screened=""))
            episodes.append(summary(arm, z))
        motion.extend(paired_axis(c, k, g, paths, AXES))
        ranks.extend(rank(c, k, g))
    if folder:
        _save(path, trial)
    return episodes, motion, goals, ranks


def pool_motion(rows):
    counts = Counter()
    side = Counter()
    for r in rows:
        counts.update(r["counts"])
        side.update(r["side"])
    out = dict(
        n=len(rows),
        positive=sum(r["positive"] for r in rows),
        root_stop=sum(bool(r["root"]) for r in rows),
        success=sum(r["success"] for r in rows),
        inferred_goal=sum(r["extrapolated"] for r in rows),
        depth=sum(r["raw"] for r in rows) / len(rows),
        matched_prefix=counts["one"] / len(rows),
    )
    for k in (
        "edges",
        "one",
        "direct",
        "direct_one",
        "borrowed",
        "borrowed_one",
        "grid_one",
        "terminal_conflict",
        "same_one",
        "delayed",
        "other",
        "unresolved",
        "stopped",
    ):
        out[k] = counts[k]
    out["match_rate"] = counts["one"] / counts["edges"] if counts["edges"] else ""
    for k in range(2, 17):
        out["k" + str(k)] = counts["k" + str(k)]
    for tag in ("cell", "xyz", "scalar"):
        times = np.array([side[tag + str(n)] for n in range(1, 17)])
        out[tag + "_exits"] = times.sum()
        out[tag + "_one"] = times[0]
        out[tag + "_mean"] = times @ np.arange(1, 17) / times.sum() if times.sum() else ""
        out[tag + "_censored_steps"] = side[tag + "_censored"]
    out["mean_start_shift"] = side["shift"] / len(rows)
    for k in (
        "mobile",
        "hidden",
        "axis_steps",
        "root_failure",
        "root_xy",
        "root_z",
        "root_tilt",
        "root_yaw",
    ):
        out[k] = side[k]
    for k in ("abs_error", "fine_error"):
        out[k] = side[k] / side["axis_steps"] if side["axis_steps"] else ""
    return out

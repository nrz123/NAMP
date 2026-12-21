"""对共同历史、逐步决策、概率去向、物理前缀和真实结果分别复核。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.resource178 import ARCHIVE, ARMS, LIMITS, NEW, STEP, base
from namp.coordinates import FineFrame
from namp.training import _digest, _save
from namp.trajectory import stage
from scenarios.shocks import Buffer

from . import resource178_changes as changes
from .arrival_audit import sign_test
from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, advance, grid_point, horizon, source
from .learning import exact
from .resource178_replay import check
from .return_trace import loss, optimal
from .reverse_audit import viable

MASS = "outside unknown tail fail goal dead repeat prune".split()
STATS = "nodes added visited depth".split() + MASS
OUTCOMES = "hit regret u u5 missing missing5 fail closed depth".split()
REASONS = ("outside", "source", "interpolated", "unsupported", "terminal", "end")
HISTORY = "raw direct aligned optimistic same_fine same_choice".split()
FAMILIES = dict(
    grid=[(a + "12", "A12") for a in "BCDE"],
    depth=[(a + str(d), a + "12") for a in LIMITS for d in (24, 48)],
)


def means(rows, keys):
    return {k: avg(rows, k) for k in keys}


def verify_layers(layers, paths, arm):
    assert 3 <= len(layers) == len(paths) <= 7
    for it, path in zip(layers, paths, strict=True):
        assert len(it) == 4 and len(path) == 3
        prev = base.CFG.budget_cap
        last = [0, 0, 0]
        for j, r in enumerate(it):
            cap = int(arm[1:]) if j else base.CFG.depth
            limit = LIMITS[arm[0]][j - 1] if j else 0
            assert r["level"] == j and 0 <= r["added"] <= limit
            assert (
                0 < r["depth"] <= cap
                and r["depth"] <= r["visited"] <= r["nodes"] <= prev + r["added"]
            )
            if j:
                new = path[j - 1]
                assert new != last and all(x >= y for x, y in zip(new, last, strict=True))
                last = new
            prev = r["nodes"]
            assert min(r[k] for k in MASS) >= 0 and abs(sum(r[k] for k in MASS) - 1) < 1e-8
            assert r["tail"] < 1e-9 or r["depth"] == cap


def metrics(r, action, ref):
    rows = r["rows"]
    assert tuple(w["cmd"] for w in rows[:5]) == CODES
    assert len(rows) == len(r["missing"])
    for w in rows:
        assert abs(sum(w[k] for k in ("u", "fail", "closed")) - 1) < 1e-9
    w = rows[r["j"]]
    cmd = base.command(action)
    assert w["cmd"] == cmd and 0 < r["base"] <= base.CAP
    i = CODES.index(cmd)
    return dict(
        cmd=cmd,
        hit=optimal(ref, i),
        regret=loss(ref, i),
        u=w["u"],
        u5=avg(rows[:5], "u"),
        missing=r["missing"][r["j"]],
        missing5=mean(r["missing"][:5]),
        fail=w["fail"],
        closed=w["closed"],
        depth=w["depth"],
        q=w["q"],
        score=w["A"],
    )


def position_error(edges, dst):
    """坐标完全失配时，按可支持的其余维度划分互斥类别。"""
    targets = {tuple(p) for p, _, mass in edges if p is not None and mass > 0}
    assert dst not in targets
    if not targets:
        return "no_position"
    if any(p[:2] == dst[:2] for p in targets):
        return "time_only"
    if any(p[2] == dst[2] for p in targets):
        return "spatial"
    return "both"


def mismatch(levels, frame, s, h):
    """直接前缀唯一。首次失配按目标坐标、真实越界、粗图提前判失败区分。"""
    if h["reason"] != "unsupported":
        return "none"
    g = levels[-1]
    by = {tuple(g["points"][i]): (i, d, edges) for i, d, _, _, edges in g["rows"]}
    for step in range(1, h["direct"] + 2):
        i, d, edges = by[grid_point(frame, s, levels)]
        assert step == d
        cmd, _ = source(levels, i)
        s = advance(s, cmd)
        event = ENV.event(s)
        dst = grid_point(frame, s, levels)
        flags = {
            flag
            for pos, flag, mass in edges
            if pos is not None and tuple(pos) == dst and mass > 0
        }
        if event not in flags:
            assert step == h["direct"] + 1
            if not flags:
                return position_error(edges, dst)
            return "missed_failure" if event else "premature_failure"
    raise AssertionError("unexplained mismatch")


def history(r, frame, s, cmd):
    by = [[] for _ in range(4)]
    for it, graphs in zip(r["layers"], r["graphs"], strict=True):
        first = None
        assert len(graphs) == 4
        for j, (k, g) in enumerate(zip(it, graphs, strict=True)):
            h = horizon(graphs[: j + 1], frame, s, allow_inferred_root=True)
            why = mismatch(graphs[: j + 1], frame, s, h)
            if j == 0:
                first = h["first"]
            assert (
                k["nodes"] == len(g["points"])
                and k["depth"] == h["raw"]
                and k["fail"] == h["fail"]
            )
            assert h["optimistic"] <= 24 - s[2]
            by[j].append(
                dict(
                    **{key: k[key] for key in STATS},
                    **{w: h[w] for w in HISTORY[:4]},
                    **{
                        "mismatch_" + key: int(why == key)
                        for key in (
                            "time_only",
                            "spatial",
                            "both",
                            "no_position",
                            "missed_failure",
                            "premature_failure",
                        )
                    },
                    inferred_root=int(h["first"] is None),
                    same_fine=int(first == h["first"]),
                    same_choice=int(cmd == h["first"]),
                    **{"stop_" + key: int(h["reason"] == key) for key in REASONS},
                )
            )
    return [means(rows, rows[0].keys()) for rows in by]


def episode(r, out, q, legal):
    c, g, a = r["case"], r["stream"], r["arm"]
    tag = dict(case=c, stream=g, arm=a)
    env = Buffer(c)
    steps = r["steps"]
    rows = []
    lost = None
    possible = tuple(env.s) in legal
    for t, (step, log) in enumerate(zip(steps, r["logs"], strict=True), 1):
        s = tuple(map(int, env.s))
        verify_layers(log["layers"], step["paths"], a)
        assert bool(log["graphs"]) == (t == STEP)
        v = metrics(log, step["action"], q[s])
        assert log["base"] == step["cost"]
        error = s in legal and v["cmd"] not in legal[s]
        if error:
            assert lost is None
            lost = t
        row = dict(
            **tag,
            step=t,
            viable=int(s in legal),
            lost=int(error),
            **v,
            calls=step["cost"],
            iterations=len(log["layers"]),
            expanded=log["chain_expanded_nodes"],
            additions=log["interpolated_points_built"],
            transfers=log["soft_transfers"],
            gain=log["gain_sum"],
            cpu=log["cpu"],
            wall=log["wall"],
        )
        rows.append(row)
        check_state(env, step)
        assert (
            tuple(env.s) == advance(s, v["cmd"], env.noise[t - 1])
            and stage(env) == step["reward"]
        )
    assert env.event(env.s) or env.steps == env.limit
    assert sum(x["cost"] for x in steps) == r["calls"]
    ok = int(not env.event(env.s))
    assert ok == int(possible and lost is None)
    out["trajectory"].extend(rows)
    out["episodes"].append(
        dict(
            **tag,
            success=ok,
            steps=len(rows),
            start_viable=int(possible),
            lost=lost,
            total=r["calls"],
            peak=max(x["cost"] for x in steps),
            rss_mib=r["rss_kib"] / 1024,
            discounted=sum(env.gamma**i * w["reward"] for i, w in enumerate(steps, 1)),
            **means(
                rows,
                OUTCOMES
                + "calls iterations expanded additions transfers gain cpu wall".split(),
            ),
        )
    )
    for j in range(4):
        stats = [means([it[j] for it in r["layers"]], STATS) for r in r["logs"]]
        out["closed_levels"].append(dict(**tag, level=j, **means(stats, STATS)))


def group(data, g, c, q, out, arms=ARMS):
    z = data["common"]
    runs = data["runs"]
    frame = FineFrame(z["h"], z["origin"])
    assert [r["arm"] for r in runs] == list(arms)
    assert z["case"] == c and z["stream"] == g
    assert z["prefix"] == runs[0]["steps"][: STEP - 1]
    tape = tuple(map(int, Buffer(c).noise))
    legal = viable(tape)
    for r in runs:
        assert (r["case"], r["stream"], r["source"]) == (c, g, z["source"])
        episode(r, out, q, legal)
        out["response"].append(
            changes.response(
                dict(case=c, stream=g, arm=r["arm"]), 1, r["logs"][0], runs[0]["logs"][0]
            )
        )
    changes.splits(runs, q, legal, out)
    if not z["options"]:
        assert len(runs[0]["steps"]) < STEP
        return
    assert set(z["options"]) == set(ARMS)
    s = tuple(map(int, z["prefix"][-1]["state"]))
    assert s[2] == STEP - 1
    log = runs[0]["logs"][STEP - 1]
    step = runs[0]["steps"][STEP - 1]
    assert z["options"]["A12"] == dict(
        action=step["action"],
        paths=step["paths"],
        **{k: v for k, v in log.items() if k not in ("cpu", "wall")},
    )
    for a in ARMS:
        r = z["options"][a]
        tag = dict(case=c, stream=g, arm=a)
        out["response"].append(changes.response(tag, STEP, r, z["options"]["A12"]))
        verify_layers(r["layers"], r["paths"], a)
        v = metrics(r, r["action"], q[s])
        levels = history(r, frame, s, v["cmd"])
        for j, w in enumerate(levels):
            out["levels"].append(dict(**tag, level=j, **w))
        out["common"].append(
            dict(
                **tag,
                x=s[0],
                y=s[1],
                **v,
                calls=r["base"],
                viable=int(s in legal),
                safe=int(s in legal and v["cmd"] in legal[s]),
                iterations=len(r["layers"]),
                **{"l3_" + k: w for k, w in levels[3].items()},
            )
        )


def bundle(raw, common, g, c, arms=ARMS):
    return dict(
        common=base.read(common / f"{g}_{c}.json.gz"),
        runs=[base.read(raw / f"{g}_{c}_{a}.json.gz") for a in arms],
    )


def holm(rows):
    bound = 0
    for m, r in zip(range(len(rows), 0, -1), sorted(rows, key=lambda x: x["p"]), strict=True):
        bound = max(bound, min(1.0, m * r["p"]))
        r["holm"] = bound


def compare(out):
    index = {
        name: {(r["case"], r["stream"], r["arm"]): r for r in out[name]}
        for name in ("episodes", "common")
    }
    for family, pairs in FAMILIES.items():
        results = []
        for a, b in pairs:
            for name, keys in (
                ("episodes", ["success", "discounted", "hit", "u"]),
                (
                    "common",
                    [
                        "hit",
                        "regret",
                        "u",
                        "u5",
                        "missing",
                        "depth",
                        "l3_raw",
                        "l3_direct",
                        "l3_aligned",
                        "l3_outside",
                        "l3_unknown",
                        "l3_tail",
                    ],
                ),
            ):
                by = index[name]
                for key in keys:
                    ds = []
                    for c in NEW:
                        for g in "ab":
                            if (c, g, a) in by:
                                x = by[c, g, a][key]
                                y = by[c, g, b][key]
                                ds.append(dict(case=c, d=x - y))
                    d, lo, hi = interval(ds, lambda r: r["d"], NEW)
                    v = dict(
                        family=family,
                        arm=a,
                        ref=b,
                        scope=name,
                        metric=key,
                        n=len(ds),
                        up=sum(w["d"] > 1e-10 for w in ds),
                        down=sum(w["d"] < -1e-10 for w in ds),
                        delta=d,
                        low=lo,
                        high=hi,
                    )
                    if key == "success":
                        assert len(ds) == 2 * len(NEW)
                        diff = [sum(w["d"] for w in ds if w["case"] == c) for c in NEW]
                        results.append(dict(**v, p=sign_test(diff)))
                    out["paired"].append(v)
        holm(results)
        out["primary"].extend(results)


def summary(out):
    for a in ARMS:
        episodes = [r for r in out["episodes"] if r["arm"] == a]
        all_steps = [r for r in out["trajectory"] if r["arm"] == a]
        selected = [r for r in out["common"] if r["arm"] == a]
        assert len(episodes) == len(NEW) * 2
        out["summary"].append(
            dict(
                arm=a,
                n=len(episodes),
                ok=sum(r["success"] for r in episodes),
                **means(episodes, ["success", "steps", "discounted", "total", "rss_mib"]),
                peak=max(r["peak"] for r in episodes),
                peak_rss=max(r["rss_mib"] for r in episodes),
                decisions=len(all_steps),
                **means(
                    all_steps,
                    OUTCOMES
                    + "calls iterations expanded additions transfers gain cpu wall".split(),
                ),
            )
        )
        out["same"].append(
            dict(
                arm=a,
                n=len(selected),
                hits=sum(r["hit"] for r in selected),
                feasible=sum(r["viable"] for r in selected),
                safe_count=sum(r["safe"] for r in selected),
                **means(
                    selected,
                    OUTCOMES
                    + ["calls", "iterations"]
                    + [k for k in selected[0] if k.startswith("l3_")],
                ),
            )
        )
        for g in "ab":
            z = [r for r in episodes if r["stream"] == g]
            out["streams"].append(
                dict(
                    arm=a,
                    stream=g,
                    n=len(z),
                    ok=sum(r["success"] for r in z),
                    **means(z, ["success", "steps", "hit", "u"]),
                )
            )
        for window, rows in [
            ("7-10", [r for r in all_steps if r["step"] in base.WINDOW]),
            ("all", all_steps),
        ]:
            out["windows"].append(
                dict(
                    arm=a,
                    window=window,
                    n=len(rows),
                    hits=sum(r["hit"] for r in rows),
                    **means(rows, OUTCOMES),
                    viable=sum(r["viable"] for r in rows),
                    lost=sum(r["lost"] for r in rows),
                )
            )
        for name in ("levels", "closed_levels"):
            for j in range(4):
                z = [r for r in out[name] if r["arm"] == a and r["level"] == j]
                out[name + "_summary"].append(
                    dict(arm=a, level=j, n=len(z), **means(z, list(z[0])[4:]))
                )
    compare(out)
    changes.summarize(out)
    changes.responses(out)


def audit(folder, raw=None, common=None, plain=None):
    assert (raw is None) == (common is None)
    q = exact()
    out = defaultdict(list)
    assert len(q) == 5400 and base.CFG.independent_interp
    for g in "ab":
        source = base.read(base.checkpoint(g))
        digest = _digest(source)
        for c in NEW:
            path = folder / f"{g}_{c}.json.gz"
            data = bundle(raw, common, g, c) if raw else base.read(path)
            assert data["common"]["source"] == digest
            group(data, g, c, q, out)
            if plain:
                check(data, plain, g, c)
            if raw:
                _save(path, data)
    summary(out)
    for k, records in out.items():
        verify_csv(folder, k, records, bool(raw))
    print({k: len(v) for k, v in out.items()})
    for r, w in zip(out["summary"], out["same"], strict=True):
        print(
            r["arm"],
            r["ok"],
            w["hits"],
            *[round(w[k], 4) for k in ("u", "l3_raw", "l3_direct", "l3_aligned")],
            round(r["cpu"], 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--common", type=Path)
    parser.add_argument("--plain", type=Path)
    args = parser.parse_args()
    audit(**vars(args))

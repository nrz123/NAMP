"""Recompute R192 from the frozen archive or verify and pack newly measured trials."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover180 import execute
from benchmarks.hover181 import holm
from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover182_verify import check_path
from benchmarks.hover192_paths import audit, geometry, level_shifts, levels_table, root_shifts
from experiments.hover180 import CAP, CFG, Hover, read, snapshot
from experiments.hover181 import stream
from experiments.hover182 import LIMITS
from experiments.hover191 import BLEND
from experiments.hover192 import ALL, CASES, CHECK, CONFIRM, MODE, ROOT
from experiments.hover192_trace import TRACED
from namp.training import _digest, _save
from namp.trajectory import stage


def metadata():
    return dict(
        cap=CAP,
        cpu=LIMITS[MODE],
        h="H",
        blend=asdict(BLEND),
        core=asdict(replace(CFG, interp_budget=0, fit=False)),
        sources={g: _digest(read(snapshot(g))) for g in "ab"},
    )


def stage_raw(folder, c, meta):
    flights = {a: read(folder / f"{c}_{a}.json.gz") for a in (ALL if c in CASES else CHECK)}
    data = dict(meta=meta, flights=flights)
    if c in CASES:
        actions = [*Hover.actions, flights["split"]["records"][0]["action"]]
        n = len(set(map(tuple, actions)))
        data["traces"] = {a: read(folder / f"trace_{c}_{a}.json.gz") for a in TRACED}
        data["returns"] = [read(folder / f"return_{c}_{j}.json.gz") for j in range(n)]
    return data


def play(c, records, forced=False):
    e = Hover(c)
    assert 0 < len(records) <= e.limit
    score = 0.0
    for i, r in enumerate(records):
        assert r["stop"] is None and 0 <= r["calls"] <= CAP and 0 <= r["cpu"] <= LIMITS[MODE]
        if forced:
            assert not e.event(e.s) and np.max(np.abs(r["action"])) <= 1
            e.step(r["action"])
            assert abs(stage(e) - r["reward"]) < 1e-12
        else:
            execute(e, r)
        score += e.gamma ** (i + 1) * r["reward"]
    assert e.event(e.s) or e.steps == e.limit
    return int(e.event(e.s) == 0), score


def episode(c, arm, z, ref, meta):
    assert (z["arm"], z["case"], z["mode"], z["limit"]) == (arm, c, MODE, meta["cpu"])
    assert z["source"] == meta["sources"][stream(c)]
    assert z["used"] == z["H"] == ref["used"] and z["origin"] == ref["origin"]
    rs = z["records"]
    ok, value = play(c, rs)
    assert rs[0]["cpu"] >= z["init"]
    for i, r in enumerate(rs):
        m = r["metrics"]
        assert r["calls"] == m["oracle_samples"] + (0 if i else len(Hover.actions) + CFG.warmup)
        assert not (
            r["fits"]
            or m["interpolated_points_built"]
            or m["coarse_frontier_added"]
            or r["direct"]["banks"]
            or r["direct"]["refinements"]
        )
        assert len(r["audit"]["q"]) == 17 and np.isfinite(r["audit"]["q"]).all()
        assert len(r["paths"]) == m["complete_iterations"]
        check_path(r["paths"], "auto_fine" if arm == "fine" else "auto_full")
        assert m["prior_calls"] == sum(map(len, r["paths"]))
        if arm == "fixed":
            assert all(p == [[0] * 5 + [k] + [0] * 6 for k in (1, 2, 3)] for p in r["paths"])
        assert r["work"][0] + r["work"][2] >= m["chain_expanded_nodes"]
    return dict(
        case=c,
        arm=arm,
        ok=ok,
        discounted=value,
        steps=len(rs),
        cpu=sum(r["cpu"] for r in rs),
        calls=sum(r["calls"] for r in rs),
        first_nodes=sum(rs[0]["work"][::2]),
        first_calls=rs[0]["calls"],
        first_cpu=rs[0]["cpu"],
        fine=sum(r["work"][0] for r in rs),
        coarse=sum(r["work"][2] for r in rs),
        searches=sum(r["metrics"]["prior_calls"] for r in rs),
        restored=sum(r["metrics"]["restored_puct_context_hits"] for r in rs),
        legacy=rs[-1]["audit"]["legacy"],
        **{
            k: sum(r["audit"][k] for r in rs)
            for k in ("visits", "history_changes", "redirected")
        },
    )


def ranking(q, values, ok):
    q = np.array(q)
    j = int(np.argmax(q))
    best = int(np.argmax(values))
    pair = np.triu_indices(len(q), 1)
    delta = (np.subtract.outer(q, q) * np.subtract.outer(values, values))[pair]
    return dict(
        top=j,
        success=int(ok[j]),
        value=values[j],
        loss=max(values) - values[j],
        hit=int(values[j] == values[best]),
        top3=int(best in np.argsort(-q, kind="stable")[:3]),
        concordance=float(np.mean((delta > 0) + 0.5 * (delta == 0))),
    )


def first_actions(out, c, data):
    f = data["flights"]
    first = {a: f[a]["records"][0] for a in ALL}
    split = first["split"]["action"]
    expected = list(dict.fromkeys(tuple(x) for x in [*Hover.actions, split]))
    gains = []
    passed = []
    for j, (act, item) in enumerate(zip(expected, data["returns"], strict=True)):
        rs = item["records"]
        assert item["case"] == c and item["source"] == f["full"]["source"]
        assert item["q"] == first["full"]["audit"]["q"]
        assert tuple(rs[0]["action"]) == tuple(item["action"]) == act
        ok, v = play(c, rs, True)
        gains.append(v)
        passed.append(ok)
        if act == tuple(first["full"]["action"]):
            assert [r["action"] for r in rs] == [r["action"] for r in f["full"]["records"]]
        out["returns"].append(
            dict(
                case=c,
                index=j,
                ok=ok,
                discounted=v,
                steps=len(rs),
                calls=sum(r["calls"] for r in rs),
                cpu=sum(r["cpu"] for r in rs),
                full_q=item["q"][j] if j < 17 else None,
                split_q=first["split"]["audit"]["q"][j] if j < 17 else None,
            )
        )
    v = np.asarray(gains[:17])
    for a, z in first.items():
        res = ranking(z["audit"]["q"], v, passed)
        out["ranking"].append(dict(case=c, arm=a, **res))
    idx = expected.index(tuple(split))
    out["forced"].append(dict(case=c, ok=passed[idx], discounted=gains[idx], index=idx))
    for a in ("full", "split"):
        z = data["traces"][a]
        # Fixed graph. Remove only the final missing penalty, leaving earlier decisions as observed.
        end = z["probes"][-1]["stages"][-1]
        q = np.array(end["q"]) + Hover(c).gamma * np.array(end["missing"])
        out["ranking"].append(dict(case=c, arm=a + "_unpenalized", **ranking(q, v, passed)))
        for k, r in enumerate(z["probes"], 1):
            for name, b in zip(
                ("pre", "coarse", "fine"),
                (r["stages"][0], r["stages"][-2], r["stages"][-1]),
                strict=True,
            ):
                out["stages"].append(
                    dict(
                        case=c,
                        arm=a,
                        it=k,
                        phase=name,
                        missing=sum(b["missing"]),
                        **ranking(b["q"], v, passed),
                    )
                )
    for arm in ("full", "fixed", "center"):
        for row in level_shifts(arm, data["traces"][arm]):
            out["writes"].append(dict(case=c, **row))
    for row in root_shifts(data["traces"]["full"]):
        out["handoff"].append(dict(case=c, **row))


def effect(out, group, a, b, key, pairs, field="ok"):
    d = [x[field] - y[field] for x, y in pairs]
    out["paired"].append(
        dict(
            group=group,
            left=a,
            right=b,
            metric=key,
            n=len(d),
            left_mean=mean(x[field] for x, y in pairs),
            right_mean=mean(y[field] for x, y in pairs),
            **interval([x["case"] for x, y in pairs], d),
            higher=sum(v > 0 for v in d),
            lower=sum(v < 0 for v in d),
            p=signed_p(d),
            holm=None,
        )
    )


def summarize(out, clocks):
    eps = {(r["case"], r["arm"]): r for r in out["episodes"]}
    for group, cases, arms in (("initial", CASES, ALL), ("replication", CONFIRM, CHECK)):
        for a in arms:
            rows = [eps[c, a] for c in cases]

            def total(k):
                return sum(r[k] for r in rows)

            n = total("steps")
            wall = np.asarray(clocks[group, a])
            assert n == len(wall)
            out["summary"].append(
                dict(
                    group=group,
                    arm=a,
                    n=len(cases),
                    ok=total("ok"),
                    steps=n,
                    cpu_ms=1000 * total("cpu") / n,
                    calls=total("calls") / n,
                    wall_p95_ms=float(np.percentile(wall * 1000, 95)),
                    within150=int(sum(wall <= 0.15)),
                    first_nodes=total("first_nodes") / len(cases),
                    first_cpu_ms=total("first_cpu") * 1000 / len(cases),
                    fine=total("fine") / n,
                    coarse=total("coarse") / n,
                    **{
                        k: total(k)
                        for k in (
                            "searches",
                            "restored",
                            "visits",
                            "history_changes",
                            "redirected",
                            "legacy",
                        )
                    },
                )
            )
        for a, b in (
            [("full", x) for x in arms if x != "full"]
            if group == "initial"
            else [("fixed", "full"), ("full", "split")]
        ):
            effect(out, group, a, b, "success", [(eps[c, a], eps[c, b]) for c in cases])
        if group == "replication":
            rows = out["paired"][-2:]
            for r, p in zip(rows, holm([r["p"] for r in rows]), strict=True):
                r["holm"] = p
    ranks = {(r["case"], r["arm"]): r for r in out["ranking"]}
    for a in (*ALL, "full_unpenalized", "split_unpenalized"):
        rows = [ranks[c, a] for c in CASES]
        out["rank_summary"].append(
            dict(
                arm=a,
                n=len(rows),
                **{k: sum(r[k] for r in rows) for k in ("success", "hit", "top3")},
                **{k: mean(r[k] for r in rows) for k in ("loss", "value", "concordance")},
            )
        )
    for k in ("success", "hit", "loss", "concordance"):
        effect(
            out,
            "rank",
            "full",
            "split",
            k,
            [(ranks[c, "full"], ranks[c, "split"]) for c in CASES],
            k,
        )
    for k in ("ok", "discounted"):
        effect(
            out,
            "first",
            "full",
            "split_first",
            k,
            [(eps[r["case"], "full"], r) for r in out["forced"]],
            k,
        )
        effect(
            out,
            "continuation",
            "split_first",
            "split",
            k,
            [(r, eps[r["case"], "split"]) for r in out["forced"]],
            k,
        )
    for k in ("ok", "discounted"):
        key = "success" if k == "ok" else "value"
        effect(
            out,
            "choice",
            "best_rep",
            "full",
            k,
            [(dict(case=c, **{k: ranks[c, "full"][key]}), eps[c, "full"]) for c in CASES],
            k,
        )


def verify(c, data, out, totals, clocks, meta):
    assert data["meta"] == meta
    flights = data["flights"]
    group = "initial" if c in CASES else "replication"
    assert set(flights) == set(ALL if c in CASES else CHECK)
    for a in ALL if c in CASES else CHECK:
        z = flights[a]
        out["episodes"].append(episode(c, a, z, flights["full"], meta))
        clocks[group, a].extend(r["wall"] for r in z["records"])
    if c in CASES:
        for a in ("full", "fixed"):
            out["geometry"].extend(geometry(c, a, data["traces"][a]))
        for a in TRACED:
            out["projection"].append(audit(c, a, data["traces"][a], flights[a], totals))
        for a, b in (
            ("split", "fine"),
            ("full", "prior"),
            ("full", "split"),
            ("full", "fixed"),
            ("full", "rotate"),
            ("full", "second"),
        ):
            x, y = [flights[k]["records"] for k in (a, b)]
            same_q = len(x) == len(y) and all(
                t["audit"]["q"] == u["audit"]["q"] for t, u in zip(x, y)
            )
            same_paths = [r["paths"] for r in x] == [r["paths"] for r in y]
            same_actions = [t["action"] for t in x] == [t["action"] for t in y]
            out["agreement"].append(
                dict(
                    case=c,
                    left=a,
                    right=b,
                    same_q=int(same_q),
                    same_actions=int(same_actions),
                    same_paths=int(same_paths),
                    same_first=int(x[0]["action"] == y[0]["action"]),
                    same_best=int(
                        np.argmax(x[0]["audit"]["q"]) == np.argmax(y[0]["audit"]["q"])
                    ),
                )
            )
        first_actions(out, c, data)


def main(raw):
    meta = metadata()
    out, totals, clocks = defaultdict(list), defaultdict(Counter), defaultdict(list)
    for c in (*CASES, *CONFIRM):
        path = ROOT / f"{c}.json.gz"
        data = stage_raw(raw, c, meta) if raw else read(path)
        verify(c, data, out, totals, clocks, meta)
        if raw:
            _save(path, data)
    out["levels"] = levels_table(totals)
    summarize(out, clocks)
    for k, rows in out.items():
        verify_csv(ROOT, k, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    main(ap.parse_args().raw)

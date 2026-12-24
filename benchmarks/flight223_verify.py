"""Rebuild the R223 tables using recorded training and actual MuJoCo control replay."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight221_verify import check_flight, save, summarize
from benchmarks.flight222_verify import checkpoint, depth, step_row
from experiments.flight223 import ARMS, TEST, study
from experiments.flight223_continue import extension
from experiments.flight223_feedback import feedback, replay
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from scenarios.flight203 import TASKS

PHASES = (("training", study), ("extended", extension), ("followup", feedback))


def weights(folder):
    # "weights" is the final field of the canonical snapshot. Avoid unpacking
    # the full PUCT tree again after checkpoint() verifies its SHA-256.
    data = gzip.decompress((folder / "learned.json.gz").read_bytes())
    tensors = json.loads(b"{" + data[data.rindex(b'"weights":') :])["weights"]
    return {k: np.asarray(v) for k, v in tensors.items()}


def training(root):
    rows, models = [], {}
    for g in "ab":
        folder = root / "start" / g
        before = checkpoint(folder)["end"]
        original = weights(folder)
        for arm in ARMS:
            start, old = before, original
            for stage, job in PHASES:
                dest = root / stage / arm / g
                m = checkpoint(dest)
                assert all(m[k] == v for k, v in job.metadata(arm, g, start).items())
                ep = m["episodes"]
                expected = replay(g, root) if stage == "followup" else job.tasks(g)
                assert [(e["seed"], e["task"]) for e in ep] == expected
                assert not set(TEST).intersection(e["seed"] for e in ep)
                pairs = [p for e in ep for p in e["window"]["pairs"]]
                updates = [u for e in ep for u in e["window"]["updates"]]
                rank = sum(u["kind"] == "trajectory_rank" for u in updates)
                aux = sum(u["kind"] == "success_visits" for u in updates)
                assert len(updates) == rank + aux
                assert aux == sum("visit_target" in p for p in pairs)
                for e in ep:
                    if e["cutoff"]:
                        assert not e["window"]["updates"] and not e["window"]["pairs"]
                    for p in e["window"]["pairs"]:
                        if "visit_target" in p:
                            assert stage == "followup" and e["event"] == 1
                            assert (
                                min(p["visit_target"]) >= 0
                                and abs(sum(p["visit_target"]) - 1) < 1e-10
                            )
                assert all(0 < n <= CAP and 0 < t <= LIMIT for e in ep for n, t in e["costs"])
                end = m["end"]
                assert end["branches"] - start["branches"] == len(ep)
                assert end["visits"] - start["visits"] == 2 * len(pairs)
                assert end["c_updates"] - start["c_updates"] == len(updates)
                new = weights(dest)
                if arm == "factors" and stage == "training":
                    rng = np.random.default_rng([m["config"]["seed"], 1])
                    old = dict(
                        old,
                        embed=np.vstack(
                            [old["embed"], rng.normal(0, 0.01, (2, old["embed"].shape[1]))]
                        ),
                    )
                assert new.keys() == old.keys()
                diff = sum(float(np.square(new[k] - old[k]).sum()) for k in new) ** 0.5
                assert bool(diff) == bool(updates)
                change = np.linalg.norm((new["embed"] - old["embed"])[13:], axis=1)
                rows.append(
                    dict(
                        arm=arm,
                        stream=g,
                        stage=stage,
                        windows=len(ep),
                        cut=sum(bool(e["cutoff"]) for e in ep),
                        pairs=len(pairs),
                        ties=sum(abs(p["gap"]) <= m["config"]["rank_min"] for p in pairs),
                        rank_updates=rank,
                        visit_updates=aux,
                        c_start=start["c_updates"],
                        c_end=end["c_updates"],
                        l2=diff,
                        negative_l2=change[0] if len(change) else 0,
                        positive_l2=change[1] if len(change) else 0,
                        visits_start=start["visits"],
                        visits_end=end["visits"],
                        parent=start["state_sha256"],
                        final=end["state_sha256"],
                    )
                )
                start, old = end, new
            models[arm, g] = start["state_sha256"]
    save(root / "training.csv", rows)
    return models


def decision(d, i, s):
    row = step_row(d, i, s)
    p = s["policy"]
    new = d["arm"] == "factors"
    assert all(r["width_C"] == (15 if new else 13) for r in p)
    assert row["calls"] == row["oracle_samples"] + 57 * (i == 0)
    upper = [m for r in p for m in r["mass"][1:]]
    choices = [n for r in p for n in r["choices"]]
    widths = p[0]["widths"]
    row.update(
        shape="-".join(map(str, widths)),
        pattern154=int(widths == [1, 15, 4]),
        best_depth05=max(depth(q["mass"][0], 0.05) for q in p),
        free_depth05=max(depth(q["mass"][0], 0.05) for q in p if q["free"]),
        coarse_lead=int(
            any(k[0] > 0 and not k[1] for q in p for k in q["contacts"][1:])
            and not row["fine_hit"]
        ),
        registered=p[-1]["registered"],
        decisions_C=len(choices),
        candidates_multiple=sum(n > 1 for n in choices),
        spatial_rows=sum(sum(r["credit_rows"]) for r in p),
        upper_depth05=max((depth(m, 0.05) for m in upper), default=0),
        upper_moves=int(any(len(m) > 1 and m[1] > 0 for m in upper)),
        upper_two=int(any(depth(m, 0.05) >= 2 for m in upper)),
        fine_two=int(row["depth05"] >= 2),
        fine_three=int(row["depth05"] >= 3),
    )
    if not new:
        assert not (
            row["value_input_rows"] or row["conditional_routes"] or row["deferred_witnesses"]
        )
    return row


def compare(root, flights, steps):
    """Bootstrap seed clusters within their two checkpoint streams, keeping tasks paired."""
    rng = np.random.default_rng(223)
    draws = np.column_stack(
        [
            rng.choice(
                [i for i, s in enumerate(TEST) if stream(s) == g], (20000, len(TEST) // 2)
            )
            for g in "ab"
        ]
    )
    rows = []

    def contrast(kind, key, pairs, scale, denom):
        def scores(arr):
            # Each row is one seed. Use sums to preserve per-attempt weighting.
            return np.array(
                [
                    [
                        sum(r[key] for r in arr if r["seed"] == s),
                        sum((r[denom] if denom else 1) for r in arr if r["seed"] == s),
                    ]
                    for s in TEST
                ],
                float,
            )

        left, right = zip(*pairs, strict=True)
        a, b = scores(left), scores(right)

        def ratio(s):
            return scale * s[..., 0] / s[..., 1]

        def change(idx):
            return ratio(b[idx].sum(axis=1)) - ratio(a[idx].sum(axis=1))

        lo, hi = np.quantile(change(draws), [0.025, 0.975])
        x, y = ratio(a.sum(axis=0)), ratio(b.sum(axis=0))
        binary = kind == "flight"
        rows.append(
            dict(
                scope=kind,
                metric=key,
                n=len(pairs),
                markov=x,
                factors=y,
                delta=y - x,
                low=lo,
                high=hi,
                gained=sum(v[key] > u[key] for u, v in pairs) if binary else "",
                lost=sum(v[key] < u[key] for u, v in pairs) if binary else "",
            )
        )

    full = [tuple(flights[a, s, t] for a in ARMS) for s in TEST for t in TASKS]
    for key in "success completed cpu_cut calls_cut boundary height positive meaningful coarse upper nonroot coarse_only upper_moves upper_two earlier upper_step_only fine".split():
        contrast("flight", key, full, 100, None)
    for key in ["cpu", "calls"]:
        contrast("attempt", key, full, 1000 if key == "cpu" else 1, "attempts")
    aligned = [
        (u, steps[ARMS[1], s, t, i])
        for (a, s, t, i), u in steps.items()
        if a == ARMS[0] and u["common"]
    ]
    for key in "depth depth01 depth05 depth10 free_depth05 best_depth05 pattern154 coarse_lead area mass2 fine_two fine_three fine all_passes registered new_registered cpu calls coarse upper_moves upper_two upper_depth05 upper_hit fine_hit".split():
        contrast("same_state", key, aligned, 1000 if key == "cpu" else 1, None)
    save(root / "paired.csv", rows)


def verify(root):
    models = training(root)
    flights, steps = {}, {}
    detail = []
    for s in TEST:
        for task in TASKS:
            trials = [read(root / "trials" / a / f"{s}_{task}.json.gz") for a in ARMS]
            assert trials[0]["env"] == trials[1]["env"]
            prefix = 0
            changed = False
            first_path_change = None
            for x, y in zip(*(d["log"] for d in trials)):
                prefix += 1
                if first_path_change is None and x["paths"] != y["paths"]:
                    first_path_change = prefix
                if x["action"] != y["action"]:
                    changed = True
                    break
                assert x["state"] == y["state"]
            for a, d in zip(ARMS, trials, strict=True):
                assert (a, s, task) == (d["arm"], d["seed"], d["task"])
                assert d["checkpoint"] == models[a, stream(s)]
                row, _ = check_flight(d)
                rr = []
                for i, record in enumerate(d["log"]):
                    r = decision(d, i, record)
                    r["common"] = int(i < prefix)
                    r["new_registered"] = r["registered"] - (rr[-1]["registered"] if rr else 0)
                    assert r["new_registered"] >= 0
                    if a == "factors":
                        assert r["spatial_rows"] == r["value_input_rows"]
                    steps[a, s, task, i + 1] = r
                    rr.append(r)
                row.update(
                    upper_moves=int(any(r["upper_moves"] for r in rr)),
                    upper_two=int(any(r["upper_two"] for r in rr)),
                    earlier=int(
                        next((i for i, r in enumerate(rr) if r["coarse_lead"]), 100)
                        < next((i for i, r in enumerate(rr) if r["fine_hit"]), 100)
                    ),
                    upper_step_only=int(any(r["coarse_lead"] for r in rr)),
                    common=prefix,
                    action_changed=int(changed),
                    peak_registered=rr[-1]["registered"] if rr else 0,
                )
                flights[a, s, task] = row
            x, y = (flights[a, s, task] for a in ARMS)
            detail.append(
                dict(
                    seed=s,
                    task=task,
                    common=prefix,
                    first_different=prefix if changed else "",
                    first_path_change=first_path_change,
                    **{
                        key + "_" + a: k[key]
                        for key in (
                            "success",
                            "steps",
                            "cpu_cut",
                            "calls_cut",
                            "coarse",
                            "upper",
                            "nonroot",
                            "positive",
                            "height",
                            "boundary",
                            "timeout",
                        )
                        for a, k in zip(ARMS, (x, y))
                    },
                )
            )
    save(root / "flights.csv", list(flights.values()))
    save(root / "matches.csv", detail)
    save(root / "steps.csv", list(steps.values()))
    totals = []
    graph = []
    for arm in ARMS:
        rr = [r for r in flights.values() if r["arm"] == arm]
        for name in ["all", *TASKS]:
            sub = rr if name == "all" else [r for r in rr if r["task"] == name]
            out = summarize(sub)
            out["task"] = name
            out.update(
                {
                    key: sum(r[key] for r in sub)
                    for key in (
                        "upper_moves",
                        "upper_two",
                        "common",
                        "action_changed",
                        "peak_registered",
                        "earlier",
                        "upper_step_only",
                    )
                }
            )
            totals.append(out)
        for scope in ("all", "same_state", "coarse"):
            sub = [
                r
                for r in steps.values()
                if r["arm"] == arm
                and (scope == "all" or r["common" if scope == "same_state" else "coarse"])
            ]
            means = "depth depth01 depth05 depth10 free_depth05 best_depth05 pattern154 coarse_lead fine_two fine_three area mass1 mass2 mass3 fine full all_passes levels coarse upper_moves upper_two upper_depth upper_depth01 upper_depth05 upper_hit fine_hit registered new_registered cpu calls fine_build_budget_omitted_mass fine_build_repeat_mass".split()
            sums = "decisions_C candidates_multiple spatial_rows value_input_rows fine_factor_layers coarse_factor_layers conditional_routes deferred_witnesses linked_targets x_vertices v_vertices r_vertices".split()
            graph.append(
                dict(
                    arm=arm,
                    scope=scope,
                    n=len(sub),
                    **{k: mean(r[k] for r in sub) for k in means},
                    **{k: sum(r[k] for r in sub) for k in sums},
                    max_error=max(r["terminal_mass_error"] for r in sub),
                )
            )
    save(root / "summary.csv", totals)
    save(root / "graph.csv", graph)
    compare(root, flights, steps)
    for x in totals:
        if x["task"] == "all":
            print(x)
    print("Verified", len(flights), "flights,", len(steps), "executed controls.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    verify(ap.parse_args().root)

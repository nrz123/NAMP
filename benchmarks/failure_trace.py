"""R164 冻结图审计。精确风险和收益均在离线核查时计算。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.failure_trace import ARCHIVE, CFG, GROUPS, PREVIOUS, Buffer, read, target
from namp.training import _digest, _save

from .endurance_inventory import action_index, survival
from .flight_trials import check_state, verify_csv
from .learning import exact
from .return_trace import commands, loss, optimal

EPS = 1e-10
MODES = ("base", "scale", "time", "history")
STAGES = ("L0", "L1", "L2", "L3", "commit", "coverage", "score")


def variants(score, values):
    x = np.array(values)
    scale = x[:, 1:5] @ (CFG.scale_decay ** -np.arange(4, dtype=float) - 1)
    time = x[:, 5] - x[:, 1:5].sum(axis=1)
    history = x[:, 0] - x[:, 6]
    assert min(min(scale), min(time)) >= -EPS
    return [np.asarray(score)] + [
        score - np.where(abs(d) < 1e-12, 0, d) for d in (scale, time, history)
    ]


def meanfield(rows, key):
    return mean(r[key] for r in rows)


def compare(rows, scope):
    cases = sorted(set(c for g, c in GROUPS))
    draws = np.random.default_rng(164).integers(len(cases), size=(10000, len(cases)))
    for mode in MODES:
        obs = np.array(
            [
                [
                    sum(r[mode + "_loss"] - r["base_loss"] for r in rows if r["case"] == c),
                    sum(r["case"] == c for r in rows),
                ]
                for c in cases
            ]
        )
        d, n = obs[draws].sum(axis=1).T
        lo, hi = np.quantile(d[n > 0] / n[n > 0], [0.025, 0.975])
        yield dict(
            scope=scope,
            mode=mode,
            n=len(rows),
            changed=sum(r[mode] != r["base"] for r in rows),
            hit=sum(r[mode + "_hit"] for r in rows),
            gain=sum(r[mode + "_hit"] > r["base_hit"] for r in rows),
            harm=sum(r[mode + "_hit"] < r["base_hit"] for r in rows),
            loss=meanfield(rows, mode + "_loss"),
            delta=obs[:, 0].sum() / len(rows),
            low=lo,
            high=hi,
        )


def analyze(out, env, step, old, new, ref, safe, tag):
    cmd = action_index(env, step["action"])

    def code(j):
        return round(2 * env.actions[j][0])

    def risk(j):
        return 1 - safe[j] / 5 ** (env.limit - env.steps)

    prev = None
    seen = 0
    ever_correct = False
    last_correct = "none"
    for it, (r, z, path) in enumerate(zip(old, new, step["paths"], strict=True), 1):
        last = int(it == len(old))
        base = dict(**tag, it=it, last=last)
        ids = commands(env, r["actions"])
        assert set(ids) == set(range(5)) and len(z["scales"]) == 4
        assert [x["exp"] for x in z["scales"]] == [[0, 0, 0], *path]
        assert np.allclose([v[0] for v in z["values"]], r["q"], atol=EPS, rtol=0)
        for k, key in [(0, "local"), (3, "backup")]:
            assert np.allclose(z["prefix"][k], r[key], atol=EPS, rtol=0)
        score = np.array(r["score"])
        covered = np.asarray(r["q"]) - env.gamma * np.array(r["missing"])
        assert max(abs(covered - CFG.risk_weight * np.array(r["std"]) - score)) < EPS
        tiers = z["scales"]
        for level, (s, t) in enumerate(zip(tiers, z["transfer"], strict=True)):
            assert abs(sum(s["hits"]) - s["fail"]) < EPS
            assert (
                abs(
                    sum(s[k] for k in ("unknown", "dead", "repeat", "pruned", "tail", "fail"))
                    - 1
                )
                < 1e-8
            )
            first = next((i + 1 for i, v in enumerate(s["hits"]) if v > EPS), 0)
            out["_chains"].append(
                dict(
                    **base,
                    level=level,
                    first=first,
                    graph=int(s["any_row"]),
                    **{
                        k: s[k] for k in ("fail", "unknown", "dead", "repeat", "pruned", "tail")
                    },
                    **{k: t[k] for k in ("n", "hist", "old_share", "incoming", "gain")},
                )
            )
        for level, e in enumerate(z["edges"], 1):
            a, b = tiers[level - 1]["fail"], tiers[level]["fail"]
            assert abs(e["absent"] + e["switched"] + e["kept"] - a) < EPS
            assert abs(e["pre"] - e["post"]) < EPS and e["error"] + e["validation_error"] < EPS
            out["_cross"].append(dict(**base, level=level, lower=a, upper=b, **e))

        def pick(vec):
            return ids[int(np.argmax(vec))]

        def margin(vec):
            best = pick(vec)
            return max(vec) - max(v for j, v in zip(ids, vec) if j != best)

        def record(stage, a, b, level=0):
            left = a[0] if stage == "iteration" else pick(a)
            right = cmd if b is None else pick(b)
            if left == right:
                return
            out["flips"].append(
                dict(
                    **base,
                    stage=stage,
                    exp="/".join(map(str, tiers[level]["exp"])),
                    before=code(left),
                    after=code(right),
                    before_hit=optimal(ref, left),
                    after_hit=optimal(ref, right),
                    delta_loss=loss(ref, right) - loss(ref, left),
                    lead_before=a[1] if stage == "iteration" else margin(a),
                    lead_after=margin(b) if b is not None else None,
                )
            )

        seq = [*z["prefix"], r["q"], covered, score]
        for k in range(1, len(seq)):
            record(STAGES[k], seq[k - 1], seq[k], k if k <= 3 else 0)
        if prev is not None:
            record("iteration", prev, r["q"])
        prev = (pick(r["q"]), margin(r["q"]))
        if last:
            record("execute", score, None)
        indices = [
            max((i for i, j in enumerate(ids) if j == cmd), key=score.__getitem__),
            max((i for i, j in enumerate(ids) if optimal(ref, j)), key=score.__getitem__),
        ]
        if last:
            indices[0] = r["actions"].index(step["action"])
        front = tiers[0]["selected"]
        assert abs(z["launch"][front] - tiers[0]["fail"]) < EPS

        def info(i, prefix):
            v = z["values"][i]
            return {
                prefix + k: value
                for k, value in dict(
                    cmd=code(ids[i]),
                    risk=risk(ids[i]),
                    launch=z["launch"][i],
                    unknown=z["launch_unknown"][i],
                    depth=z["launch_depth"][i],
                    stale_mass=z["retained"][i][0],
                    stale_value=z["retained"][i][1],
                    pen=sum(v[1:5]),
                    coarse=sum(v[2:5]),
                    q=v[0],
                    score=score[i],
                    hist_delta=v[6] - v[0],
                ).items()
            }

        d = info(indices[0], "")
        seen += int(d["launch"] > EPS)
        hits = [optimal(ref, pick(vec)) for vec in seq]
        ever_correct = ever_correct or any(hits)
        if any(hits):
            last_correct = str(it) + "-" + STAGES[max(i for i, v in enumerate(hits) if v)]
        row = dict(
            **base,
            best_score_cmd=code(pick(score)),
            any_correct=int(ever_correct),
            last_correct=last_correct,
            local_hit=hits[0],
            commit_hit=hits[4],
            fresh_fine=z["values"][indices[0]][1],
            fresh_L1=z["values"][indices[0]][2],
            fresh_L2=z["values"][indices[0]][3],
            fresh_L3=z["values"][indices[0]][4],
            hit=optimal(ref, cmd),
            loss=loss(ref, cmd),
            front=code(ids[front]),
            fine=tiers[0]["fail"],
            graph=int(tiers[0]["any_row"]),
            top=tiers[-1]["fail"],
            seen=seen,
            **d,
            **info(indices[1], "opt_"),
            **{k: code(pick(v)) for k, v in zip(STAGES, seq, strict=True) if k != "score"},
        )
        out["rounds"].append(row)
        if last:
            decision = row.copy()
            for name, vec in zip(MODES, variants(score, z["values"]), strict=True):
                j = pick(vec)
                decision.update(
                    {
                        name: code(j),
                        name + "_loss": loss(ref, j),
                        name + "_hit": optimal(ref, j),
                    }
                )
            out["decisions"].append(decision)


def summarize(out):
    def group(r, scope):
        return scope == "all" or (
            6 <= r["step"] <= 10 if scope == "prepare" else r["step"] == 8
        )

    for scope in ("all", "prepare", "step8"):

        def subset(key):
            return [r for r in out[key] if group(r, scope)]

        ds = subset("decisions")
        out["sensitivity"].extend(compare(ds, scope))
        for name, rows in [
            ("total", ds),
            ("wrong", [r for r in ds if not r["hit"]]),
            ("risk50_wrong", [r for r in ds if not r["hit"] and r["risk"] >= 0.5]),
        ]:
            if not rows:
                continue
            out["visibility"].append(
                dict(
                    scope=scope,
                    subset=name,
                    n=len(rows),
                    hit=sum(r["hit"] for r in rows),
                    **{
                        k: sum(r[k] > EPS for r in rows)
                        for k in (
                            "graph",
                            "fine",
                            "launch",
                            "seen",
                            "pen",
                            "coarse",
                            "opt_launch",
                            "opt_pen",
                        )
                    },
                    never_correct=sum(not r["any_correct"] for r in rows),
                    missing_all=sum(r["unknown"] >= 1 - EPS for r in rows),
                    stale_all=sum(r["stale_mass"] >= 1 - EPS for r in rows),
                    both=sum(
                        r["unknown"] >= 1 - EPS and r["stale_mass"] >= 1 - EPS for r in rows
                    ),
                    earlier_only=sum(r["seen"] > 0 and r["launch"] <= EPS for r in rows),
                    launch_no_pen=sum(r["launch"] > EPS and r["pen"] <= EPS for r in rows),
                    **{
                        "avg_" + k: meanfield(rows, k)
                        for k in (
                            "risk",
                            "opt_risk",
                            "launch",
                            "opt_launch",
                            "pen",
                            "opt_pen",
                            "coarse",
                            "opt_coarse",
                            "fresh_fine",
                            "fresh_L1",
                            "fresh_L2",
                            "fresh_L3",
                            "unknown",
                            "stale_mass",
                            "stale_value",
                            "opt_stale_mass",
                        )
                    },
                )
            )
        for k in range(1, 1 + max(r["it"] for r in ds)):
            rs = [r for r in subset("rounds") if r["it"] == k]
            fs = [r for r in subset("flips") if r["it"] == k]
            out["timing"].append(
                dict(
                    scope=scope,
                    it=k,
                    n=len(rs),
                    last=sum(r["last"] for r in rs),
                    launch=sum(r["launch"] > EPS for r in rs),
                    pen=sum(r["pen"] > EPS for r in rs),
                    **{
                        stage + "_harm": sum(
                            x["stage"] == stage and x["before_hit"] > x["after_hit"] for x in fs
                        )
                        for stage in (*STAGES[1:], "iteration", "execute")
                    },
                )
            )
        for level in range(4):
            rows = [r for r in subset("_chains") if r["level"] == level]

            def total(k):
                return sum(r[k] for r in rows)

            first = [r["first"] for r in rows if r["first"]]
            out["chains"].append(
                dict(
                    scope=scope,
                    level=level,
                    n=len(rows),
                    graph=total("graph"),
                    contact=len(first),
                    first_mean=mean(first),
                    **{
                        k: meanfield(rows, k)
                        for k in ("fail", "unknown", "dead", "repeat", "pruned", "tail")
                    },
                    updated=total("n"),
                    historical=total("hist"),
                    old_weight=total("old_share") / total("hist"),
                    injected=total("incoming"),
                    weight=total("gain") / total("incoming") if total("incoming") else None,
                )
            )
            if level == 0:
                continue
            rows = [r for r in subset("_cross") if r["level"] == level]
            out["crossing"].append(
                dict(
                    scope=scope,
                    level=level,
                    n=len(rows),
                    **{
                        k: total(k)
                        for k in ("rows", "positive", "inferred", "error", "validation_error")
                    },
                    drop=sum(r["lower"] > r["upper"] + EPS for r in rows),
                    vanish=sum(r["lower"] > EPS >= r["upper"] for r in rows),
                    rise=sum(r["lower"] + EPS < r["upper"] for r in rows),
                    appear=sum(r["upper"] > EPS >= r["lower"] for r in rows),
                    **{k: total(k) / total("lower") for k in ("absent", "switched", "kept")},
                )
            )
        for last in (0, 1):
            for stage in (*STAGES[1:], "iteration", "execute"):
                rows = [
                    r
                    for r in subset("flips")
                    if r["stage"] == stage and (not last or r["last"])
                ]
                out["ranking"].append(
                    dict(
                        scope=scope,
                        last_only=last,
                        stage=stage,
                        flips=len(rows),
                        gain=sum(r["before_hit"] < r["after_hit"] for r in rows),
                        harm=sum(r["before_hit"] > r["after_hit"] for r in rows),
                        tied=sum(
                            r["lead_before"] <= EPS
                            or (r["lead_after"] is not None and r["lead_after"] <= EPS)
                            for r in rows
                        ),
                        delta_sum=sum(r["delta_loss"] for r in rows),
                    )
                )


def audit(folder, pack):
    out = defaultdict(list)
    ref, safe = exact(), survival()
    assert asdict(CFG) == read(PREVIOUS / "config.json.gz")
    folder.mkdir(parents=True, exist_ok=True)
    for g, c in GROUPS:
        old = read(target(PREVIOUS, g, c))
        raw = read(target(pack or folder, g, c))
        assert raw["case"] == c and raw["stream"] == g and raw["main"] == _digest(old["main"])
        assert raw["source"] == old["main"]["source"]
        env = Buffer(c)
        for step, a, b in zip(old["main"]["steps"], old["trace"], raw["trace"], strict=True):
            state = tuple(env.s)
            analyze(
                out,
                env,
                step,
                a,
                b,
                ref[state],
                safe[state],
                dict(case=c, stream=g, step=env.steps + 1),
            )
            check_state(env, step)
        assert env.event(env.s) == -1
        out["episodes"].append(
            dict(
                case=c,
                stream=g,
                steps=env.steps,
                source=raw["source"],
                main=raw["main"],
                audit=_digest(raw),
            )
        )
        if pack:
            _save(target(folder, g, c), raw)
    assert (len(out["rounds"]), len(out["decisions"])) == (3880, 822)
    summarize(out)
    for k, rows in out.items():
        if k.startswith("_"):
            continue
        data = [
            {
                key: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
                for key, v in row.items()
            }
            for row in rows
        ]
        verify_csv(folder, k, data, bool(pack))
        print(k, len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    audit(args.folder, args.pack)

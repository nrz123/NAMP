"""独立回放 R167。精确标签仅在规划结束后使用。"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.arrival_audit import ARCHIVE, ARMS, CAP, NEW, OLD, previous
from experiments.horizon_audit import STEP, Buffer, checkpoint, command, read
from experiments.reliable import evaluate
from experiments.return_trace import PRIOR
from namp.coordinates import FineFrame
from namp.training import _digest, _save
from namp.trajectory import stage

from .flight_trials import check_state, verify_csv
from .horizon_audit import avg, interval
from .horizon_paths import CODES, ENV, advance, horizon, snap, switching, tables
from .learning import exact
from .return_trace import loss, optimal


def mismatch(frame, s, a, groups):
    y = advance(s, a)
    truth = None if ENV.event(y) else y

    def point(v):
        return None if v is None else snap(frame, v)

    assert len(groups) == 2 and len(groups[0]) == len(groups[1]) in (2, 4)
    draws = [None if ENV.event(v) else tuple(v) for group in groups for v in group]
    valid = [v[0] for v in draws if v is not None]
    return dict(
        miss=mean(v != truth for v in draws),
        grid=mean(point(v) != point(truth) for v in draws),
        event_error=mean((v is None) != (truth is None) for v in draws),
        dx=abs(mean(valid) - truth[0]) if valid and truth else None,
    )


def analyze(out, tag, s, data, q):
    rec = data["record"]
    frame = FineFrame(data["h"], data["origin"])
    cmd = command(rec["action"])
    idx = CODES.index(cmd)
    _, late, safe = tables()
    assert [a for a, _ in rec["scores"]][:5] == ENV.actions.tolist()
    rounds = rec["graphs"]
    assert 3 <= len(rounds) <= 7
    views = []
    flips = []
    for i, graphs in enumerate(rounds, 1):
        assert len(graphs) == 4
        v = [horizon(graphs[: tier + 1], frame, s) for tier in range(4)]
        views.append(v)
        for tier, w in enumerate(v):
            out["levels"].append(
                dict(
                    **tag,
                    it=i,
                    level=tier,
                    same=int(w["first"] == v[0]["first"]),
                    fine=v[0]["direct"],
                    **w,
                )
            )
        for r in switching(graphs[0], frame, s):
            flips.append(r)
            out["switches"].append(dict(**tag, it=i, **r))
    acts = []
    for j, (a, groups, forced) in enumerate(
        zip(CODES, rec["samples"], rec["forced"], strict=True)
    ):
        err = mismatch(frame, s, a, groups)
        if tag["arm"] != "A":
            assert err["miss"] == 0
        risk = 1 - safe[s][j] / 5 ** (ENV.limit - s[2])
        unavoidable = int(late[s][j] is not None)
        hit = forced["hit"]
        assert 0 <= hit <= 1 and 0 <= forced["unknown"] <= 1
        acts.append(
            dict(
                **tag,
                cmd=a,
                chosen=int(j == idx),
                **err,
                **forced,
                risk=risk,
                unavoidable=unavoidable,
                abs_gap=abs(hit - risk),
                nom_gap=abs(hit - unavoidable),
                high_miss=int(risk >= 0.5 and hit == 0),
            )
        )
    out["actions"].extend(acts)
    # 探索性检查。用相同调档量的代表动作查询末轮图，不追加补点。
    chosen = acts[idx]
    first = views[-1][0]["first"]
    out["handoff"].append(
        dict(
            **tag,
            forward=first,
            final=cmd,
            changed=int(first != cmd),
            represented=sum(v[0]["first"] == cmd for v in views),
            depth=chosen["depth"],
            unknown=chosen["unknown"],
            hit=chosen["hit"],
            risk=chosen["risk"],
            optimal=optimal(q[s], idx),
        )
    )
    reachable = [f for f in flips if f["reachable"]]
    n = len(views)
    out["decisions"].append(
        dict(
            **tag,
            x=s[0],
            y=s[1],
            cmd=cmd,
            optimal=optimal(q[s], idx),
            loss=loss(q[s], idx),
            risk=acts[idx]["risk"],
            n=n,
            miss=avg(acts, "miss"),
            gap=avg(acts, "abs_gap"),
            fine=mean(v[0]["direct"] for v in views),
            coarse=mean(v[3]["direct"] for v in views),
            aligned=mean(v[3]["aligned"] for v in views),
            raw=mean(v[3]["raw"] for v in views),
            flips=len(flips),
            reachable=len(reachable),
            bad=sum(f["old_safe"] > f["new_safe"] for f in reachable),
            good=sum(f["old_safe"] < f["new_safe"] for f in reachable),
            noise_harm=sum(f["harm"] for f in flips) / n,
            noise_gain=sum(f["gain"] for f in flips) / n,
        )
    )


def check(out, record, source, q, plain=False):
    c, g, arm = [record[k] for k in ("case", "stream", "arm")]
    cold = c in OLD
    tag = dict(case=c, stream=g, arm=arm)
    env = Buffer(c)
    if cold:
        prior = previous(g, c)
        prefix = prior["main"]["steps"]
        assert record.get("skipped", False) == (len(prefix) < STEP)
        if record.get("skipped"):
            return
        assert not record["steps"] and record["source"] == prior["source"]
        for step in prefix[: STEP - 1]:
            check_state(env, step)
        if arm == "A":
            assert [
                record["calls"],
                len(record["record"]["graphs"]),
                record["record"]["action"],
            ] == prior["controls"]["base"]["ends"][0]
    assert record["source"] == source
    calls = record["calls"]
    stopped = record["stopped"]
    sample = record["record"]
    if cold:
        assert 45 <= calls <= CAP and (not stopped or calls == CAP)
        if not stopped:
            analyze(out, dict(**tag, group="matched"), tuple(env.s), record, q)
    else:
        steps = record["steps"]
        if plain and arm == "A":
            direct = evaluate(PRIOR, "buffer", g, "r32", c)
            assert calls == direct["calls"] and source == direct["source"]
            assert _digest(
                [{k: v for k, v in r.items() if k != "cost"} for r in steps]
            ) == _digest(direct["steps"])
        assert calls == sum(row["cost"] for row in steps) + CAP * stopped
        assert (sample is not None) == (len(steps) >= STEP)
        _, late, safe = tables()
        for i, row in enumerate(steps, 1):
            assert 0 <= row["cost"] <= CAP and 3 <= len(row["paths"]) <= 7
            assert all(len(path) == 3 for path in row["paths"])
            s = tuple(env.s)
            if i == STEP:
                assert sample["action"] == row["action"]
                assert row["paths"] == [
                    [level["exp"] for level in v[1:]] for v in sample["graphs"]
                ]
                analyze(out, dict(**tag, group="live"), s, record, q)
            j = CODES.index(command(row["action"]))
            regret = (max(safe[s]) - safe[s][j]) / 5 ** (env.limit - s[2])
            check_state(env, row)
            assert stage(env) == row["reward"]
            out["trajectory"].append(
                dict(
                    **tag,
                    step=i,
                    x=s[0],
                    y=s[1],
                    cmd=CODES[j],
                    cost=row["cost"],
                    n=len(row["paths"]),
                    optimal=optimal(q[s], j),
                    loss=loss(q[s], j),
                    avoidable=int(None in late[s] and late[s][j] is not None),
                    safety_loss=regret,
                )
            )
        assert stopped or env.event(env.s) or env.steps == env.limit
        out["episodes"].append(
            dict(
                **tag,
                success=int(env.steps == env.limit and not env.event(env.s)),
                discounted=sum(env.gamma**i * r["reward"] for i, r in enumerate(steps, 1)),
                steps=env.steps,
                calls=calls,
                cost=calls / env.steps,
                peak=max(r["cost"] for r in steps),
                stopped=int(stopped),
            )
        )
    out["runs"].append(
        dict(
            **tag,
            calls=calls,
            stopped=int(stopped),
            admitted=record["stats"].get("admitted", 0),
            multiple=record["stats"].get("multiple", 0),
        )
    )


def summarize(out):
    for group, seeds, rows, keys in [
        ("closed", NEW, out["episodes"], ["success", "discounted", "steps", "calls", "cost"]),
        (
            "matched",
            OLD,
            [r for r in out["decisions"] if r["group"] == "matched"],
            [
                "optimal",
                "loss",
                "risk",
                "miss",
                "gap",
                "fine",
                "coarse",
                "aligned",
                "bad",
                "good",
                "noise_harm",
                "noise_gain",
            ],
        ),
    ]:
        pairs = defaultdict(dict)
        for r in rows:
            pairs[r["case"], r["stream"]][r["arm"]] = r
        for arm in ARMS:
            for k in keys:
                z = [
                    dict(case=c, value=p[arm][k], diff=p[arm][k] - p["A"][k])
                    for (c, g), p in pairs.items()
                    if "A" in p and arm in p
                ]
                alpha = 0.05 / 3 if k == "success" else 0.05
                delta, lo, hi = interval(z, lambda r: r["diff"], list(seeds), alpha)
                out["summary"].append(
                    dict(
                        group=group,
                        arm=arm,
                        metric=k,
                        count=len(z),
                        value=avg(z, "value"),
                        delta=delta,
                        low=lo,
                        high=hi,
                        alpha=alpha,
                    )
                )


def sign_test(differences):
    """两条流按种子一起翻转。零差不影响精确双侧概率。"""
    ways = {0: 1}
    for d in differences:
        nxt = defaultdict(int)
        for t, n in ways.items():
            nxt[t + d] += n
            nxt[t - d] += n
        ways = nxt
    return sum(v for t, v in ways.items() if abs(t) >= abs(sum(differences))) / sum(
        ways.values()
    )


def extra(out):
    episodes = out["episodes"]
    trajectory = defaultdict(list)
    for r in out["trajectory"]:
        trajectory[r["case"], r["stream"], r["arm"]].append(r)
    for arm in ARMS:
        group = [r for r in episodes if r["arm"] == arm]
        counts = [sum(r["success"] for r in group if r["case"] == c) for c in NEW]
        base = [
            sum(r["success"] for r in episodes if r["arm"] == "A" and r["case"] == c)
            for c in NEW
        ]
        p = sign_test([v - b for v, b in zip(counts, base, strict=True)])
        out["paired"].append(
            dict(
                arm=arm,
                success=sum(counts),
                seeds=sum(v > 0 for v in counts),
                both=counts.count(2),
                p=p,
                adjusted=min(1.0, p * 3),
            )
        )
        for cap in (8000, 10000, 12000, 16000):
            completed = failed = limited = 0
            lengths = []
            for e in group:
                cost = steps = 0
                for r in trajectory[e["case"], e["stream"], arm]:
                    if cost + r["cost"] > cap:
                        break
                    steps += 1
                    cost += r["cost"]
                lengths.append(steps)
                if steps < e["steps"] or e["stopped"]:
                    limited += 1
                elif e["success"]:
                    completed += 1
                else:
                    failed += 1
            out["caps"].append(
                dict(
                    arm=arm,
                    cap=cap,
                    success=completed,
                    failed=failed,
                    limited=limited,
                    steps=mean(lengths),
                )
            )
    for group in ("matched", "live"):
        for arm in ARMS:

            def subset(k):
                return [r for r in out[k] if r["arm"] == arm and r["group"] == group]

            a = subset("actions")
            d = subset("decisions")
            f = subset("switches")
            high = [r for r in a if r["risk"] >= 0.5]
            coarse = [r for r in subset("levels") if r["level"] == 3 and r["same"]]
            out["details"].append(
                dict(
                    group=group,
                    arm=arm,
                    decisions=len(d),
                    optimal=sum(r["optimal"] for r in d),
                    actions=len(a),
                    miss=avg(a, "miss"),
                    grid=avg(a, "grid"),
                    event_error=avg(a, "event_error"),
                    dx=avg(a, "dx"),
                    contact=avg(a, "hit"),
                    unknown=avg(a, "unknown"),
                    risk=avg(a, "risk"),
                    gap=avg(a, "abs_gap"),
                    nominal=avg(a, "nom_gap"),
                    high=len(high),
                    zero=sum(r["high_miss"] for r in high),
                    rounds=sum(r["n"] for r in d),
                    same=len(coarse),
                    fine=avg(coarse, "fine"),
                    direct=avg(coarse, "direct"),
                    aligned=avg(coarse, "aligned"),
                    raw=avg(coarse, "raw"),
                    flips=len(f),
                    reachable=sum(r["reachable"] for r in f),
                    bad=sum(r["bad"] for r in d),
                    good=sum(r["good"] for r in d),
                    safe=sum(r["new_safe"] or 0 for r in f),
                    arrived=sum(r["arrival"] for r in f),
                    harm=sum(r["harm"] for r in f),
                    gain=sum(r["gain"] for r in f),
                )
            )


def audit(folder, pack, plain):
    q = exact()
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    out = defaultdict(list)
    folder.mkdir(exist_ok=True, parents=True)
    specs = [(g, c, a) for c in (*OLD, *NEW) for g in "ab" for a in ARMS]
    for i in range(0, len(specs), 32):
        chunk = specs[i : i + 32]
        path = folder / f"batch_{i // 32:02}.json.gz"
        records = (
            [read(pack / f"{g}_{c}_{a}.json.gz") for g, c, a in chunk] if pack else read(path)
        )
        for (g, c, a), r in zip(chunk, records, strict=True):
            assert (r["stream"], r["case"], r["arm"]) == (g, c, a)
            check(out, r, sources[g], q, plain)
        if pack:
            _save(path, records)
    summarize(out)
    extra(out)
    for k, data in out.items():
        rows = [
            {
                a: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
                for a, v in r.items()
            }
            for r in data
        ]
        verify_csv(folder, k, rows, bool(pack))
        print(k, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.plain)

"""检查四组配对实验及训练存档，额外用场景动力学离线核查可行性。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from namp.training import _summary
from scenarios.run import ARMS, GROUPS, ROOT, STREAMS

from .audit import audit_stream, check, summary
from .feasibility import feasible, representative_path, safety_margin
from .train import read_state


def inspect(row):
    env = GROUPS[row["group"]][0](row["case"])
    current = env.s
    n = env.limit
    viable = feasible(env, current, n)
    can = viable
    first_loss = 0
    extra = Counter()
    for window in row["windows"]:
        for step in window["steps"]:
            n -= 1
            action = step["action"]
            predicted = env.transition(current, action)
            check(list(predicted) == step["state"], "transition mismatch")
            check(env.event(predicted) == step["event"], "event mismatch")
            after = feasible(env, predicted, n)
            if can and not after:
                first_loss = env.limit - n
            if not can:
                check(not after, "infeasible state recovered")
            log = step.get("verification")
            if ARMS[row["arm"]].get("verify_unknown"):
                check(log is not None and bool(log["checks"]) == (log["unknown"] > 0),
                      "verification trigger")
                if not log["checks"]:
                    check(log["calls"] == 0 and log["original"] == action, "unexpected change")
            else:
                check(not log or not log["checks"], "unexpected verification")
            if log and log["checks"]:
                check(log["unknown"] > 0, "checked assigned choice")
                extra["verified"] += 1
                extra["verification_calls"] += log["calls"]
                original = log["original"]
                if original != action:
                    extra["changed"] += 1
                    orig_ok = feasible(env, env.transition(current, original), n)
                    extra["rescued"] += int(after and not orig_ok)
                    extra["harmed"] += int(orig_ok and not after)
                verify_log(log, step, env, current, n)
            current, can = predicted, after
    check((row["status"] == 1) == can, "outcome")
    check(n == 0 or env.event(current), "unfinished trajectory")
    for name, metric in (("verified", "verified_decisions"), ("changed", "changed_decisions"),
                         ("verification_calls", "verification_calls")):
        check(extra[name] == row["metrics"].get(metric, 0), "verification count")
    check(row["calls"] == 40 + len(env.actions) + row["metrics"].get("oracle_samples", 0)
          + extra["verification_calls"], "dynamics count")
    return dict(feasible=int(viable), loss_step=first_loss,
                **{k: extra[k] for k in ("verified", "changed", "rescued", "harmed",
                                         "verification_calls")})


def verify_log(log, step, env, state, remaining):
    """用独立模拟器复现已检查候选及调用次数。"""
    candidates = step["candidates"]
    rank = sorted(range(len(candidates)), key=lambda j: (
        candidates[j][0] != log["original"], -candidates[j][1]))
    checks = []
    count = 0
    fallback = None
    for j in rank:
        a = candidates[j][0]
        target = env.transition(state, a)
        count += 1
        if env.event(target) < 0:
            checks.append([j, "fail_now"])
            continue
        if fallback is None:
            fallback = a
        if not remaining or env.event(target) > 0:
            checks.append([j, "terminal_ok"])
            break
        for b in env.actions:
            count += 1
            if env.event(env.transition(target, b)) >= 0:
                checks.append([j, "witness"])
                break
        else:
            checks.append([j, "no_witness"])
            continue
        break
    else:
        a = fallback if fallback is not None else log["original"]
    check(a == step["action"] and checks == log["checks"] and count == log["calls"],
          "invalid short-horizon decision")


def summarize(rows):
    stats = summary(rows)
    for key in ("feasible", "restored_hits", "verified", "verification_calls", "changed", "rescued", "harmed"):
        stats[key] = sum(r[key] for r in rows)
    stats["calls_per_step"] = stats["calls"] / stats["steps"]
    return stats


def main(folder):
    arms, states, table = {}, {}, {}
    for arm in ARMS:
        arms[arm] = {}
        states[arm] = []
        for group in GROUPS:
            for stream in STREAMS:
                (path,) = (ROOT / "history/R130" / group).glob(f"{stream}_*.json.gz")
                start = _summary(read_state(path))
                base = GROUPS[group][1] + 2000 + list(STREAMS).index(stream) * 100
                rows, status = audit_stream(folder, group, stream, arm, start, base)
                states[arm].append(status)
                for r in rows:
                    case = r["case"]
                    raw = folder / arm / group / stream / f"{case}.json"
                    data = json.loads(raw.read_bytes())
                    check(data["arm"] == arm, "arm recorded incorrectly")
                    check(data["metrics"]["largest_split"] <= ARMS[arm].get("sample_cap", 8),
                          "sampling exceeded cap")
                    r.update(inspect(data))
                    r["restored_hits"] = data["metrics"].get("restored_puct_context_hits", 0)
                    arms[arm][case] = r
        check(len(arms[arm]) == 60, "case count")
        table[arm] = {}
        for g in (*GROUPS, "all"):
            rows = [r for r in arms[arm].values() if g == "all" or r["group"] == g]
            stats = summarize(rows)
            delta = [r["success"] - arms["baseline"][r["case"]]["success"] for r in rows]
            stats.update(gains=delta.count(1), losses=delta.count(-1))
            table[arm][g] = stats
            print(arm, g, stats["success"], stats["gains"], stats["losses"],
                  stats["steps"], stats["calls"], round(stats["calls_per_step"], 2))
    pairs = []
    for case, r in arms["baseline"].items():
        pair = dict(group=r["group"], series=r["series"], case=case, feasible=r["feasible"])
        env = GROUPS[r["group"]][0](case)
        margin = safety_margin(env)
        check((margin > 1e-9) == r["feasible"] == representative_path(env),
              "initial feasibility witnesses disagree")
        pair["max_margin"] = margin
        for arm, sample in arms.items():
            check(sample[case]["feasible"] == r["feasible"], "feasibility")
            for k in ("success", "steps", "calls", "loss_step", "verified", "changed",
                      "verification_calls", "rescued", "harmed"):
                pair[f"{arm}_{k}"] = sample[case][k]
        pairs.append(pair)
    with (folder / "pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=pairs[0])
        writer.writeheader()
        writer.writerows(pairs)
    for name, obj in (("states", states), ("summary", table)):
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    main(cli.parse_args().folder)

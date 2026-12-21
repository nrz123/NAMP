"""Count timed planning calls, separating policy budgets from offline replay."""

from collections import defaultdict

from benchmarks.flight197_verify import costs
from experiments.flight200 import ROOT, TRAIN
from experiments.flight200_run import ARMS
from experiments.hover180 import read


def planning(item):
    for arm in ARMS:
        for record in item[arm]["log"]:
            yield arm, (record["calls"], record["cpu"])
    for arm in ("pre", "post"):
        for probe in item[arm + "_pairs"]:
            yield "audit_replan", probe["cost"]
            seen = set()
            for key in ("off", "zero"):
                if key not in probe:
                    continue
                x = probe[key]
                yield "audit_" + key, (x["calls"], x["cpu"])
                if x["branch"] is not None and tuple(x["action"]) not in seen:
                    seen.add(tuple(x["action"]))
                    for _, n, t in x["branch"]["log"]:
                        yield "audit_continuation", (n, t)
    for probe in item["fine"]:
        yield "fine_replan", probe["cost"]
        x = probe["alt"]
        yield "fine_off", (x["calls"], x["cpu"])
    actions = item["actions"]
    if actions:
        for cost in actions["costs"]:
            yield "menu_replan", cost
        for record in actions["records"]:
            for trial in record["trials"]:
                for _, n, t in trial["log"]:
                    yield "menu_continuation", (n, t)
            retest = record["retest"]
            if retest:
                for key in ("off", "zero"):
                    yield "retest_replan", retest[key]["cost"]
                for trial in (retest["full"], retest["off"]["trial"], retest["zero"]["trial"]):
                    for _, n, t in trial["log"]:
                        yield "retest_continuation", (n, t)


def totals(items):
    output = defaultdict(list)
    for label, cost in items:
        costs(*cost)
        output[label].append(cost)
    for label, seq in output.items():
        calls, cpu = zip(*seq)
        yield dict(
            phase=label,
            decisions=len(seq),
            calls=sum(calls),
            cpu=sum(cpu),
            max_calls=max(calls),
            max_cpu=max(cpu),
        )


def training(root=ROOT):
    for g in TRAIN:
        episodes = read(root / "center" / g / "training.json.gz")["episodes"]
        for e in episodes:
            for c in e["costs"]:
                yield "training", c

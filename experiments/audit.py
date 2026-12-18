"""检查重置范围、每次续训前后衔接和反馈账目，按相同案例配对。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from namp.training import _summary
from scenarios.run import GROUPS, ROOT, STREAMS

from .train import COUNTS, read_state


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit_lane(folder, group, series, arm):
    (source,) = (ROOT / "history/R129" / group).glob(f"{series}_*.json.gz")
    original = read_state(source)
    cleared = read_state(folder / "start" / group / f"{series}.json.gz")
    check(cleared == dict(original, tree=[]), "changed fields outside the search tree")
    previous = _summary(cleared if arm == "reset" else original)
    base = GROUPS[group][1] + 1000 + 100 * list(STREAMS).index(series)
    return audit_stream(folder, group, series, arm, previous, base)


def audit_stream(folder, group, series, arm, before, base):
    previous = before
    records = []
    for case in range(base, base + COUNTS[group]):
        row = json.loads((folder / arm / group / series / f"{case}.json").read_bytes())
        training = row["training"]
        check(
            (row["case"], row["group"], row["series"]) == (case, group, series), "case identity"
        )
        check(training["loaded"] and previous == training["before"], "checkpoint continuity")
        end = training["after"]
        windows = row["windows"]
        steps = [d for w in windows for d in w["steps"]]
        updates = sum(w["c_updates"] for w in windows)
        visits = sum(w["credits"] for w in windows)
        check(end["c_updates"] - previous["c_updates"] == updates, "C updates")
        check(end["visits"] - previous["visits"] == visits, "PUCT visits")
        check(end["branches"] - previous["branches"] == len(windows), "window count")
        check(len(steps) == row["steps"] == row["metrics"]["direction_searches"], "steps")
        check(all(len(w["steps"]) == 4 for w in windows[:-1]), "window length")
        check(1 <= len(windows[-1]["steps"]) <= 4, "final window")
        for d in steps:
            a, b, c = d["passes"]
            check(a["search"] and not b["search"] and not c["search"], "extra search")
            check(a["path"] == b["path"] == c["path"], "scale path")
        records.append(
            dict(
                group=group,
                series=series,
                case=case,
                success=int(row["status"] == 1),
                calls=row["calls"],
                steps=len(steps),
                windows=len(windows),
                visits=visits,
                updates=updates,
                final_score=row["score"],
                quality=mean(d["score"] for d in steps),
            )
        )
        previous = end
    final = _summary(read_state(folder / arm / "models" / group / f"{series}.json.gz"))
    check(final == previous, "final snapshot")
    check(
        final["c_sha256"] != before["c_sha256"] and final["contexts"] > 0,
        "learner did not change",
    )
    return records, dict(group=group, series=series, before=before, after=final)


def summary(rows):
    return dict(
        cases=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("success", "steps", "calls", "windows", "visits", "updates")
        },
        mean_score=mean(r["final_score"] for r in rows),
        mean_quality=mean(r["quality"] for r in rows),
    )


def main(folder):
    samples, states = {}, {}
    for arm in ("reset", "control"):
        samples[arm], states[arm] = [], []
        for group in GROUPS:
            for series in STREAMS:
                records, state = audit_lane(folder, group, series, arm)
                samples[arm].extend(records)
                states[arm].append(state)
    pairs = []
    for x, y in zip(samples["reset"], samples["control"], strict=True):
        pair = {k: x[k] for k in ("group", "series", "case")}
        check(all(pair[k] == y[k] for k in pair), "unpaired records")
        for arm, row in (("reset", x), ("control", y)):
            pair.update(
                {
                    arm + "_" + k: v
                    for k, v in row.items()
                    if k not in ("group", "series", "case")
                }
            )
        pairs.append(pair)
    with (folder / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    report = {}
    for group in [*GROUPS, "all"]:
        report[group] = {
            arm: summary([r for r in rows if group == "all" or r["group"] == group])
            for arm, rows in samples.items()
        }
        selected = [p for p in pairs if group == "all" or p["group"] == group]
        report[group]["reset_only"] = sum(
            p["reset_success"] > p["control_success"] for p in selected
        )
        report[group]["control_only"] = sum(
            p["reset_success"] < p["control_success"] for p in selected
        )
    (folder / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (folder / "states.json").write_text(json.dumps(states, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=Path("results"), nargs="?")
    main(parser.parse_args().folder)

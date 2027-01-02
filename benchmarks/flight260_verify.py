"""Standard-library recheck of all new trajectories from the compressed ledger."""

import argparse
import csv
import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path


def table(folder, name):
    with (folder / (name + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def key(row):
    return row["scene"], row["seed"], row["task"]


def end(r):
    if r["cut"]:
        return r["cut"]
    if r["event"] == "1":
        return "success"
    if r["event"] == "-1":
        return "post" if int(r["post_hit"]) else "boundary"
    assert r["event"] == "0" and r["step"] == "16"
    return "limit"


def verify(root):
    schedule = {key(r): r for r in table(root, "design")}
    assert len(schedule) == 2880 and len({r["initial"] for r in schedule.values()}) == 1440
    runs = {}
    for b in "ABC":
        for r in table(root, "episodes_" + b):
            idx = (*key(r), r["arm"])
            assert idx not in runs and r["batch"] == b
            runs[idx] = r
    repeat = {(*key(r), r["arm"]): r for r in table(root, "repeat")}
    assert len(runs) == 8640 and len(repeat) == 288
    groups = {"primary": runs, "serial": repeat}
    seen = defaultdict(set)
    timing = Counter()
    ledger = table(root, "inventory")
    assert len(ledger) == 26
    for f in ledger:
        path = root / "traces" / (f["path"] + ".gz")
        data = gzip.decompress(path.read_bytes())
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
        rows = list(csv.DictReader(data.decode().splitlines()))
        assert len(rows) == int(f["decisions"])
        tag = "serial" if f["path"].startswith("serial/") else "primary"
        segments = defaultdict(list)
        order = defaultdict(list)
        for r in rows:
            idx = (*key(r), r["arm"])
            if r["step"] == "1":
                order[key(r)].append(r["arm"])
            part = segments[idx]
            assert int(r["step"]) == len(part) + 1 <= 16
            assert not part or (not part[-1]["cut"] and part[-1]["event"] == "0")
            assert 0 <= int(r["calls"]) <= 8000 and 0 <= float(r["cpu"])
            if not r["cut"]:
                assert float(r["cpu"]) <= 3.0
            part.append(r)
        for k, actual in order.items():
            expected = schedule[k]["order"].split("/")
            assert actual == (expected[::-1] if tag == "serial" else expected)
        for idx, part in segments.items():
            assert idx not in seen[tag]
            seen[tag].add(idx)
            x = groups[tag][idx]
            prefix = "serial_" if tag == "serial" else ""
            assert end(part[-1]) == x[prefix + "outcome"]
            assert sum(int(r["calls"]) for r in part) == int(x[prefix + "calls"])
            assert abs(sum(float(r["cpu"]) for r in part) - float(x[prefix + "cpu"])) < 1e-7
            if tag == "primary" and idx[-1] == "R256":
                full_before = False
                for step in part:
                    full = step["full"] == "1"
                    group = (
                        "full_later"
                        if full and full_before
                        else "full_first"
                        if full
                        else "other"
                    )
                    timing[group] += 1
                    if float(step["cpu"]) > 0.15:
                        timing[group + "_over150"] += 1
                    full_before |= full
            if tag == "primary":
                assert len(part) == int(x["decisions"])
                assert max(float(r["cpu"]) for r in part) == float(x["max_cpu"])
                assert str(order[idx[:3]].index(idx[3]) + 1) == x["order"]
    assert all(seen[k] == v.keys() for k, v in groups.items())
    entries = table(root, "pairs")
    assert len(entries) == 5760
    checked = set()
    for r in entries:
        k = key(r)
        idx = (*k, r["reference"])
        assert idx not in checked and r["reference"] in ("D24", "S12")
        checked.add(idx)
        assert (
            r["after"] == runs[(*k, "R256")]["outcome"] and r["before"] == runs[idx]["outcome"]
        )
        assert int(r["gain"]) == int(r["after"] == "success") - int(r["before"] == "success")
    assert [r for r in entries if int(r["gain"])] == table(root, "flips")
    for r in table(root, "summary"):
        if r["scope"] != "new":
            continue
        v = [x for x in runs.values() if x["arm"] == r["arm"]]
        counts = Counter(x["outcome"] for x in v)
        assert len(v) == int(r["n"]) == 2880
        for k in ("success", "post", "boundary", "limit"):
            assert int(r[k]) == counts[k]
        assert int(r["cuts"]) == counts["cpu"] + counts["calls"]
        assert sum(int(x["calls"]) for x in v) == int(r["calls"])
        assert abs(sum(float(x["cpu"]) for x in v) - float(r["cpu"])) < 1e-7
    print("R256 timing", dict(timing))
    for ref in ("D24", "S12"):
        matched = [
            key(r)
            for r in entries
            if r["reference"] == ref and r["before"] == r["after"] == "success"
        ]
        delta = {}
        for metric in ("calls", "cpu"):
            left, right = [
                sum(float(runs[(*k, a)][metric]) for k in matched) for a in ("R256", ref)
            ]
            delta[metric] = round(100 * (left / right - 1), 3)
        print("Matched successful flights", ref, len(matched), delta)
    print(
        "verified",
        len(runs),
        "new flights,",
        len(repeat),
        "repeat flights,",
        len(entries),
        "paired outcomes",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    verify(ap.parse_args().folder)

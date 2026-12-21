"""事后对齐首次分歧时同一首查行为的短层评分与完整前缀评分。"""

import argparse
import csv
from pathlib import Path
from statistics import median

from experiments.budget174 import ARCHIVE, NEW, base

from .flight_trials import verify_csv


def audit(folder, pack):
    with (folder / "first_changes.csv").open(encoding="utf-8") as fp:
        cases = {
            (r["case"], r["stream"], r["contrast"][0]): r
            for r in csv.DictReader(fp)
            if r["contrast"] in ("D-B", "E-B") and r["same_history"] == "1"
        }
    records = []
    for i in range(len(NEW) // 2):
        chunk = {
            (str(r["case"]), r["stream"], r["arm"]): r
            for r in base.read(folder / f"batch_{i:02}.json.gz")
        }
        for (c, g, a), r in chunk.items():
            ref = cases.get((c, g, a))
            if not ref:
                continue
            t = int(ref["step"]) - 1
            old = chunk[c, g, "B"]["logs"][t]
            new = r["logs"][t]
            assert old["rows"] == new["rows"]
            b = old["data"]["B"]["items"][0]
            items = new["data"][a]["items"]
            record = dict(
                case=c,
                stream=g,
                arm=a,
                step=t + 1,
                short_success=ref["left_success"],
                b_success=ref["right_success"],
                cmd=old["rows"][b["index"]]["cmd"],
                short_cmd=ref["left"],
                b_cmd=ref["right"],
                full_status=b["status"],
                full_depth=len(b["seq"]),
                short_depth=None,
                short_delta=None,
                full_delta=None,
                first_negative=None,
                kind="unmatched",
            )
            if items and b["status"] != "limit":
                z = items[0]
                h = len(z["seq"])
                assert (
                    z["index"] == b["index"]
                    and z["seq"] == b["seq"][:h]
                    and z["plans"] == b["plans"][: len(z["plans"])]
                )
                series = [p["score"] for p in b["plans"]]
                if b["status"] == "failed":
                    series.append(-1)
                first = next((k for k, v in enumerate(series, 1) if v < 0), None)
                kind = "same_depth" if h == len(b["seq"]) else "shorter"
                if h < len(b["seq"]) and z["delta"] > 0 > b["delta"]:
                    kind = "positive_to_negative"
                elif h < len(b["seq"]) and z["delta"] < 0 < b["delta"]:
                    kind = "negative_to_positive"
                record.update(
                    short_depth=h,
                    short_delta=round(z["delta"], 10),
                    full_delta=round(b["delta"], 10),
                    first_negative=first,
                    kind=kind,
                )
            records.append(record)
    assert len(records) == len(cases)
    verify_csv(folder, "signs", records, pack)
    for a in "DE":
        for kind in sorted(set(r["kind"] for r in records)):
            d = [r for r in records if r["arm"] == a and r["kind"] == kind]
            if d:
                print(
                    a,
                    kind,
                    len(d),
                    sum(int(r["short_success"]) for r in d),
                    sum(int(r["b_success"]) for r in d),
                    median(r["first_negative"] for r in d)
                    if all(r["first_negative"] for r in d)
                    else None,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

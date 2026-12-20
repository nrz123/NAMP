"""独立旧值分解核对，终止质量按备份与历史混合的权重统计。"""

import argparse
from pathlib import Path
from statistics import mean

from experiments.inheritance_audit import read
from experiments.reverse_audit import ARCHIVE, NEW, old_cases
from namp.training import _save

from .flight_trials import verify_csv
from .reverse_audit import csvrows


def audit(folder, pack):
    specs = [(g, c) for g, c, _ in old_cases()] + [(g, c) for c in NEW for g in "ab"]
    target = folder / "lineage.json.gz"
    source = [read(pack / f"{g}_{c}.json.gz") for g, c in specs] if pack else read(target)
    tables = dict(zip(specs, source, strict=True))
    out = []
    for r in csvrows(folder, "nodes"):
        if r["arm"] != "C" or not int(r["writer"]):
            continue
        g, c, t = r["stream"], int(r["case"]), int(r["step"])
        item = next(
            z
            for z in read(folder / f"batch_{(c - 169101) // 4 if c in NEW else 8:02}.json.gz")
            if z["case"] == c and z["stream"] == g and z["arm"] == "C"
        )
        info = next(z for z in item["items"] if z["step"] == t)
        assert len(info["nodes"]) == 1
        node = info["nodes"][0]
        row = node["rows"][node["pick"]]
        source_state = [float(r["src_x"]), float(r["src_y"]), t + 1]
        point = next(k for k, w, v, step, it, src in row["writers"] if src == source_state)
        w, vec = next(
            (weight, v)
            for step, pt, j, k, weight, v in tables[g, c]
            if step == t and pt == node["point"] and j == node["pick"] and k == point
        )
        assert (
            abs(sum(vec[:3]) - float(r["writer_value"])) < 1e-9
            and abs(w - float(r["weight"])) < 1e-9
        )
        assert abs(sum(vec[3:6]) - 1) < 1e-9
        out.append(
            dict(
                group=r["group"],
                case=c,
                stream=g,
                step=t,
                category=r["category"],
                different=r["different"],
                **{
                    k: round(v, 12)
                    for k, v in zip(
                        ("reward", "cost", "fail", "open_tail", "failed", "complete", "depth"),
                        vec,
                        strict=True,
                    )
                },
            )
        )
    if pack:
        _save(target, source)
    verify_csv(folder, "history", out, bool(pack))
    for group in ("R168", "new"):
        for category in ("doomed", "error", "safe"):
            s = [r for r in out if r["category"] == category and r["group"] == group]
            print(
                group,
                category,
                len(s),
                "100% open",
                sum(r["open_tail"] == 1 for r in s),
                {
                    k: round(mean(r[k] for r in s), 6)
                    for k in (
                        "reward",
                        "cost",
                        "fail",
                        "open_tail",
                        "failed",
                        "complete",
                        "depth",
                    )
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.pack)

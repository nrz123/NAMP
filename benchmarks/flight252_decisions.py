"""What happened at the first different physical action? Each trajectory counts once."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read
from benchmarks.flight250_effects import read as table
from benchmarks.flight252 import COLUMNS


def analyze(folder, out):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    records = []
    for pair in table(folder, "pairs"):
        if pair["reference"] != "R251" or int(pair["cut"]):
            continue
        key = pair["scene"], int(pair["seed"]), pair["task"]
        a, b = [data[(*key, k)] for k in ("R251", "R252")]
        step = int(pair["action_step"])
        first = next((i for i, r in enumerate(b, 1) if r["full"] == "1"), 0)
        gain = int(pair["gain"])
        assert all(
            x["action"] == y["action"]
            for x, y in zip(a[: step - 1] if step else a, b[: step - 1] if step else b)
        )
        tag = "same"
        checked = changed = prior_lost = 0
        rho = ""
        if step:
            assert first and step >= first and a[step - 1]["action"] != b[step - 1]["action"]
            r = b[step - 1]
            z = read(r)
            rho = z["rho"]
            f = z.get("forecast")
            if step == first:
                tag = "discovery"
            elif f and f["selected"] >= 0:
                tag = "conditional" if rho else "zero_mean"
                checked = int(bool(f["pressure"]))
                changed = int(f["changed"])
                prior_lost = int(bool(b[step - 2]["policy"]) and not f["prior_hit"])
            elif int(r["full"]):
                tag = "replan"
            else:
                tag = "other_screen"
        else:
            assert not gain
        records.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                first_full=first,
                step=step,
                stage=tag,
                rho=rho,
                pressure=checked,
                switched=changed,
                prior_lost=prior_lost,
                before=pair["before"],
                after=pair["after"],
                gain=gain,
            )
        )
    groups = defaultdict(list)
    for r in records:
        groups[r["stage"]].append(r)
    totals = []
    for label, rows in sorted(groups.items()):
        totals.append(
            dict(
                stage=label,
                n=len(rows),
                gained=sum(r["gain"] == 1 for r in rows),
                lost=sum(r["gain"] < 0 for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("pressure", "switched", "prior_lost")},
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "decisions.csv", records)
    write(out / "regimes.csv", totals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    analyze(args.folder, args.output)

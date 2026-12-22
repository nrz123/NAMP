"""Reconcile requested controls with executed controls and first-attempt cutoffs."""

import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "portability211"


def same(a, b, tol=1e-6):
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) <= tol


def analyze(arm, root=ROOT):
    with (root / "attempts.csv").open() as f:
        issues = [v for v in csv.DictReader(f) if v["phase"] == "trials" and v["arm"] == arm]
    flagged = {(int(r["seed"]), r["task"]) for r in issues}
    cut = {(int(r["seed"]), r["task"]) for r in issues if r["issue"] == "cpu_cutoff"}
    wins = set()
    outcomes = {}
    steps = inherited = repeated = matched = previews = retained = 0
    shifted = far = 0
    for group in ("a", "b"):
        with gzip.open(root / "records" / f"trials_{group}_{arm}.json.gz") as f:
            flights = json.load(f)
        for d in flights:
            key = (d["seed"], d["task"])
            assert key not in outcomes and d["arm"] == arm
            outcomes[key] = d["event"]
            if d["event"] == 1:
                wins.add(key)
            for s in d["log"]:
                steps += 1
                requests = s["requests"]
                if requests and requests[0][0] == "preview":
                    previews += 1
                    retained += same(s["action"], requests[0][1])
                    shifted += not same(s["action"], requests[0][1], 0.1)
                if s["selected_source"] == "inherited":
                    inherited += 1
                    hits = [r for r in requests if same(s["action"], r[1])]
                    matched += bool(hits)
                    far += not any(same(s["action"], r[1], 0.1) for r in requests)
                    repeated += any(r[3] == "local" for r in hits)
    assert len(outcomes) == 224
    for r in issues:
        assert outcomes[int(r["seed"]), r["task"]] == int(r["event"])
    return dict(
        arm=arm,
        n=len(outcomes),
        success=len(wins),
        cpu_cutoffs=len(cut),
        wins_without_cutoffs=len(wins - cut),
        wins_without_flagged=len(wins - flagged),
        steps=steps,
        first_preview=previews,
        preview_retained=retained,
        preview_shifted_gt_0_1=shifted,
        final_inherited=inherited,
        matched_request=matched,
        once_local=repeated,
        never_requested=inherited - matched,
        no_nearby_request=far,
    )


if __name__ == "__main__":
    rows = [analyze(a) for a in ("control", "p1", "p3", "p6", "p12")]
    with (ROOT / "outcomes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

"""Offline diagnostic of the exact direction choices on the first base decision."""

import argparse
from multiprocessing import get_context
from unittest.mock import patch

from benchmarks.flight_trials import verify_csv
from experiments.hover180 import read
from experiments.hover181_warm import preload
from experiments.hover195 import CASES, ROOT, trial
from namp.puct import PUCT


def measure(c):
    rank = PUCT.rank
    observations = []

    def record(node, prior, budget, exploration=0.0):
        scores, ranked = rank(node, prior, budget, exploration)
        assert not exploration
        seen = int(node.visits.sum().item() > 0)
        changed = int(int(prior.argmax()) != int(ranked[0]))
        assert seen or not changed
        observations.append((seen, changed))
        return scores, ranked

    with patch.object(PUCT, "rank", record):
        z = trial(c, "base", audit=True)
    assert z["stop"] is None and len(observations) == sum(map(len, z["paths"]))
    return dict(
        case=c,
        decision=z["details"]["decision"],
        requests=len(observations),
        nonempty=sum(v for v, _ in observations),
        winner_changed=sum(v for _, v in observations),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        rows = pool.map(measure, CASES, chunksize=1)
    for r in rows:
        rec = read(ROOT / f"{r['case']}.json.gz")["flights"]["base"]["records"][0]
        assert (
            rec["decision"] == r["decision"] and r["requests"] == rec["metrics"]["prior_calls"]
        )
    verify_csv(ROOT, "rank", rows, args.save)
    print("verified", len(rows), sum(r["requests"] for r in rows))

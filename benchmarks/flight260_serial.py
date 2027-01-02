"""Secondary reverse-order timing check. These tasks never enter the primary twice."""

import argparse
from pathlib import Path

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight242_summary import same_history
from benchmarks.flight249_serial import rerun
from benchmarks.flight256 import flight
from benchmarks.flight260 import ARMS, BATCHES, COLUMNS, design, scopes


def reverse(parity):
    for j, batch in enumerate(BATCHES):
        # One seed per stratum per cohort. Alternate the stream by stratum.
        keep = {ids[(i + j) % 2] for i, (_, ids) in enumerate(scopes(batch))}
        for name, cls, s, t, order in design(batch):
            if s in keep and (s - 101) % 2 == parity:
                yield name, cls, s, t, order[::-1]


def verify(root, out):
    test = trials((root / "serial").glob("stream*.csv"), COLUMNS)
    keys = [row for i in (0, 1) for row in reverse(i)]
    assert len(keys) == 96 and len(test) == 96 * len(ARMS)
    wanted = {(n, s, t) for n, _, s, t, _ in keys}
    old = {}
    for b in BATCHES:
        dataset = trials((root / b).glob("*.csv"), COLUMNS)
        for key, seq in dataset.items():
            if key[:3] in wanted:
                old[key] = seq
    assert old.keys() == test.keys()
    rows = []
    for n, cls, s, t, order in keys:
        for a in order:
            k = (n, s, t, a)
            x, y = old[k], test[k]
            common = 0
            for r, z in zip(x, y):
                if z["cut"] or r["cut"]:
                    break
                same_history(r, z)
                common += 1
            assert common == min(len(x) - bool(x[-1]["cut"]), len(y) - bool(y[-1]["cut"]))
            if not (x[-1]["cut"] or y[-1]["cut"]):
                assert common == len(x) == len(y)
            record = dict(scene=n, seed=s, task=t, arm=a, steps_equal=common)
            for tag, seq in (("primary", x), ("serial", y)):
                record[tag + "_outcome"] = replay(cls, s, t, a, seq)[0]
                record[tag + "_calls"] = sum(int(r["calls"]) for r in seq)
                record[tag + "_cpu"] = round(sum(float(r["cpu"]) for r in seq), 8)
            rows.append(record)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "repeat.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", type=Path)
    g.add_argument("--verify", type=Path)
    args = ap.parse_args()
    if args.root:
        assert not list((args.folder / "serial").glob("stream*.csv"))
        rerun(args.root, args.folder / "serial", design=reverse, rollout=flight)
    else:
        verify(args.folder, args.verify)

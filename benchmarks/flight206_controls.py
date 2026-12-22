"""When does the intervention first change a real decision? Check the unchanged prefix."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight204_motion import compress, ordinary
from benchmarks.flight204_span import map_word
from benchmarks.flight206_probe import LOW, isolate, projected
from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight206 import ROOT, TEST
from experiments.flight206_run import ARMS, CAPS
from experiments.hover180 import read
from namp.coordinates import FineFrame
from scenarios.flight203 import TASKS

CONTROLS = (("pre_restore4", "pre_base4"), *((f"restore{i}", f"base{i}") for i in CAPS))


def delta(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))


def first_change(g, left, right):
    rest, ref = g[left], g[right]
    a, b = rest["log"], ref["log"]
    hit = next((i for i, x in enumerate(a) if x["recoveries"]), None)
    common = hit if hit is not None else len(a)
    assert len(b) >= common + int(hit is not None)
    for i in range(common):
        x, y = a[i], b[i]
        assert all(x[k] == y[k] for k in x if k != "cpu")
    if hit is None:
        assert len(a) == len(b) and rest["event"] == ref["event"]
        assert rest["initial"] == ref["initial"]
    first = next(
        (i for i, (x, y) in enumerate(zip(a, b)) if delta(x["action"], y["action"]) > 1e-6),
        None,
    )
    if first is not None:
        assert hit is not None and first >= hit
    q = Counter(
        flights=1,
        same_prefix=common,
        opportunities=int(hit is not None),
        at_start=int(hit == 0),
        ever_changed=int(first is not None),
        win=int(rest["event"] == 1 and ref["event"] != 1),
        loss=int(rest["event"] != 1 and ref["event"] == 1),
        restore_success=int(rest["event"] == 1 and hit is not None),
        ref_success=int(ref["event"] == 1 and hit is not None),
    )
    if hit is not None:
        x, y = a[hit], b[hit]
        q.update(
            at_trigger=x["recoveries"],
            q_changed=int(delta(x["q"], y["q"]) > 1e-9),
            value_changed=int(delta(x["v"], y["v"]) > 1e-9),
            action_changed=int(first == hit),
            later_changed=int(first is not None and first > hit),
            scales_changed=int(x["paths"] != y["paths"]),
            contacts_changed=int(x["contacts"] != y["contacts"]),
        )
    return q


def geometry(f):
    result = defaultdict(Counter)
    for parts in f["initial"]:
        for path in parts[1:]:
            exits = compress(map_word(ordinary(parts[0]), path["exp"]))
            emitted = ordinary(path)[1:]
            first = bool(exits and emitted and exits[0][1] == emitted[0])
            second = bool(first and len(emitted) > 1)
            terminal = bool(first and len(path["modal"]) > 1 and path["modal"][1][1] in (-1, 1))
            q = Counter(
                chains=1,
                blocked=int(path["root_code"] != 0),
                moved=int(bool(emitted)),
                matched_first=int(first),
                two_ordinary=int(second),
                second_terminal=int(terminal),
                second_goal=int(terminal and path["modal"][1][1] == 1),
                second_failure=int(terminal and path["modal"][1][1] == -1),
                second_none=int(first and not second and not terminal),
                second_borrowed=int(second and path["modal"][1][-1]),
                used_recovery=int(bool(path["restored"])),
                **{
                    k: path["stats"].get(k, 0)
                    for k in ("sole_stop", "mixed", "stop_motion", "expanded")
                },
            )
            for name in ("all", ("zero", "one", "many")[min(2, len(exits))]):
                result[name].update(q)
    return result


def repeat_example():
    def x(i):
        return (i - 1,) + LOW[1:]

    seq = [x(i) for i in [0, 1, 0, 1, 2]]
    assert [projected(i)[0] for i in seq] == [0, 0, 0, 0, 1]
    p = setup(Limited(TEST.start, "farther"))
    p.boundary.frame = FineFrame([0.1] * 12, LOW)
    # A LawView exports one selected row per fine source. Keep its final exit.
    pairs = list(dict(zip(seq, seq[1:])).items())
    assert pairs == [(x(0), x(1)), (x(1), x(2))]
    for b in CAPS:
        for case, more in (("return", []), ("return_stay", [(x(2), x(3))])):
            for restore in (False, True):
                r = isolate(p, pairs + more, b, restore)
                yield dict(
                    case=case,
                    cap=b,
                    restore=int(restore),
                    stop=r["stop"],
                    predictions=len(r["emitted"]),
                    installed=len(r["modeled"]),
                    restored=r["restored"],
                    inserted=r["inserted"],
                )


def verify(root, stage):
    effects = defaultdict(Counter)
    stats = defaultdict(Counter)
    for c in TEST:
        trials = read(root / "trials" / f"{c}.json.gz")
        for t in TASKS:
            g = trials[t]
            for a, b in CONTROLS:
                effects[a, b].update(first_change(g, a, b))
            for a in ARMS:
                for k, r in geometry(g[a]).items():
                    stats[a, k].update(r)
    for stem, keys, data in (
        ("triggers", ("restore", "base"), effects),
        ("projected", ("arm", "exits"), stats),
    ):
        fields = sorted({k for x in data.values() for k in x})
        seq = [dict(zip(keys, k), **{x: q[x] for x in fields}) for k, q in data.items()]
        table(root / (stem + ".csv"), seq, stage)
    table(root / "returns.csv", list(repeat_example()), stage)
    print(
        "Checked",
        sum(x["same_prefix"] for x in effects.values()),
        "plans before first recovery",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", action="store_true")
    args = ap.parse_args()
    verify(args.root, args.stage)

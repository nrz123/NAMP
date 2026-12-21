"""用 R178 同一套判据重放 R179，另核对时钟、干预次数及独立批次。"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from experiments.clock179 import ARCHIVE, ARMS, NEW, STEP, base, clock_limit
from namp.coordinates import FineFrame
from namp.training import _digest, _save

from . import clock179_matched as matched
from . import resource178 as prior
from . import resource178_changes as changes
from .flight_trials import verify_csv
from .horizon_audit import interval
from .horizon_paths import source
from .learning import exact

NAMES = tuple(a + "12" for a in ARMS)
PAIRS = [(a, "A12") for a in NAMES[1:]]


@contextmanager
def design(seeds):
    # R178 审计器使用后缀表示链深。R179 的字母只标识时间规则，插值上限全部是 4。
    with (
        patch.multiple(
            prior,
            ARMS=NAMES,
            NEW=seeds,
            LIMITS=dict.fromkeys(ARMS, (4, 4, 4)),
            FAMILIES={"clock": PAIRS},
        ),
        patch.object(changes, "ARMS", NAMES),
    ):
        yield


def load_group(raw, g, c):
    return dict(
        common=base.read(raw / f"{g}_{c}_probe.json.gz"),
        runs=[base.read(raw / f"{g}_{c}_{a}.json.gz") for a in ARMS],
    )


def check_time(paths, cap):
    assert all(
        0 <= exp[2] <= cap and all(0 <= v <= 3 for v in exp) for it in paths for exp in it
    )


def time_rows(rec, frame, tag, out):
    ticks = 1 << clock_limit(frame)
    for n, (it, graphs) in enumerate(zip(rec["paths"], rec["graphs"], strict=True), 1):
        assert [g["exp"] for g in graphs] == [[0, 0, 0], *it]
        for j, g in enumerate(graphs):
            total = foreign = inferred = 0
            projected = 0
            for i, depth, _, _, edges in g["rows"]:
                total += 1
                expected = (STEP - 2 + depth) * ticks
                _, fine = source(graphs[: j + 1], i)
                if fine is None:
                    inferred += 1
                elif graphs[0]["points"][fine][2] != expected:
                    foreign += 1
                if g["points"][i][2] * (1 << g["exp"][2]) != expected:
                    projected += 1
            if g["exp"][2] <= clock_limit(frame):
                assert projected == foreign == 0
            out["clock"].append(
                dict(
                    **tag,
                    iteration=n,
                    level=j,
                    time_exp=g["exp"][2],
                    rows=total,
                    inferred=inferred,
                    wrong_source=foreign,
                    off_tick=projected,
                )
            )


def group(data, g, c, q, out):
    z = data["common"]
    f = FineFrame(z["h"], z["origin"])
    assert clock_limit(f) == 2
    limits = dict(A=3, B=0, C=1, D=2, E=3)
    runs = []
    for a, r in zip(ARMS, data["runs"], strict=True):
        assert r["arm"] == a
        paths = [path for s in r["steps"] for path in s["paths"]]
        check_time(paths, limits[a])
        counts = r["counts"]
        assert counts.get("searches", 0) == (len(paths) * 3 if a in "BCD" else 0)
        assert counts.get("blocked_best", 0) <= counts.get("searches", 0)
        assert a == "E" or not counts.get("blocked_transfer", 0)
        key = dict(case=c, stream=g, arm=a + "12")
        out["interventions"].append(
            dict(
                **key,
                iterations=len(paths),
                at_two=sum(it[-1][2] == 2 for it in paths),
                at_three=sum(it[-1][2] == 3 for it in paths),
                blocked_best=counts.get("blocked_best", 0),
                blocked_transfer=counts.get("blocked_transfer", 0),
            )
        )
        if z["options"]:
            rec = z["options"][a]
            check_time(rec["paths"], limits[a])
            time_rows(rec, f, key, out)
        runs.append(dict(r, arm=a + "12"))
    mapped = dict(z, options={a + "12": r for a, r in z["options"].items()})
    prior.group(dict(common=mapped, runs=runs), g, c, q, out, NAMES)
    matched.evaluate(data, q, out)


def batches(out, seeds):
    for name, batch in (
        ("initial", seeds[: len(seeds) // 2]),
        ("replication", seeds[len(seeds) // 2 :]),
        ("both", seeds),
    ):
        for a in NAMES:
            rows = [r for r in out["episodes"] if r["arm"] == a and r["case"] in batch]
            samples = [r for r in out["common"] if r["arm"] == a and r["case"] in batch]
            out["batches"].append(
                dict(
                    batch=name,
                    arm=a,
                    n=len(rows),
                    ok=sum(r["success"] for r in rows),
                    success=mean(r["success"] for r in rows),
                    discounted=mean(r["discounted"] for r in rows),
                    states=len(samples),
                    hits=sum(r["hit"] for r in samples),
                    **prior.means(
                        samples,
                        [
                            "l3_aligned",
                            "l3_raw",
                            "l3_mismatch_time_only",
                            "l3_fail",
                            "u",
                            "depth",
                            "regret",
                        ],
                    ),
                )
            )
    for a in NAMES:
        logs = [r for r in out["interventions"] if r["arm"] == a]
        out["implementation"].append(
            dict(
                arm=a,
                **{
                    k: sum(r[k] for r in logs)
                    for k in (
                        "iterations",
                        "at_two",
                        "at_three",
                        "blocked_best",
                        "blocked_transfer",
                    )
                },
            )
        )
        for j in range(4):
            rows = [r for r in out["clock"] if r["arm"] == a and r["level"] == j]
            out["clocks"].append(
                dict(
                    arm=a,
                    level=j,
                    iterations=len(rows),
                    **{
                        k: sum(r[k] for r in rows)
                        for k in ("rows", "inferred", "wrong_source", "off_tick")
                    },
                )
            )
    by = {(r["case"], r["stream"], r["arm"]): r for r in out["common"]}
    for a, b in PAIRS:
        for metric in (
            "l3_mismatch_time_only",
            "l3_mismatch_spatial",
            "l3_fail",
            "l3_stop_interpolated",
            "l3_same_choice",
        ):
            ds = [
                dict(case=c, d=r[metric] - by[c, g, b][metric])
                for (c, g, k), r in by.items()
                if k == a
            ]
            d, lo, hi = interval(ds, lambda x: x["d"], seeds)
            out["paired"].append(
                dict(
                    family="clock",
                    arm=a,
                    ref=b,
                    scope="common",
                    metric=metric,
                    n=len(ds),
                    up=sum(x["d"] > 1e-10 for x in ds),
                    down=sum(x["d"] < -1e-10 for x in ds),
                    delta=d,
                    low=lo,
                    high=hi,
                )
            )


def audit(folder, raw=None, plain=None, seeds=NEW):
    from .clock179_replay import check

    q = exact()
    out = defaultdict(list)
    assert len(q) == 5400
    with design(seeds):
        for g in "ab":
            digest = _digest(base.read(base.checkpoint(g)))
            for c in seeds:
                path = folder / f"{g}_{c}.json.gz"
                data = load_group(raw, g, c) if raw else base.read(path)
                assert data["common"]["source"] == digest
                group(data, g, c, q, out)
                if plain:
                    check(data, plain, g, c)
                if raw:
                    _save(path, data)
        prior.summary(out)
        batches(out, seeds)
        matched.summary(out, NAMES)
    for k, rows in out.items():
        for r in rows:
            for field in ("arm", "ref"):
                if field in r:
                    assert r[field] in NAMES
                    r[field] = r[field][0]
        verify_csv(folder, k, rows, bool(raw))
    print({k: len(v) for k, v in out.items()})
    for r, w in zip(out["summary"], out["same"], strict=True):
        print(
            r["arm"],
            r["ok"],
            w["hits"],
            *[round(w[k], 4) for k in ("u", "l3_raw", "l3_aligned", "l3_mismatch_time_only")],
            round(r["cpu"], 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--plain", type=Path)
    audit(**vars(parser.parse_args()))

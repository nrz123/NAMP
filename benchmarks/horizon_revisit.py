"""R165 已知漏报个案的探索性重放，不参加 R166 新样本检验。"""

import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.horizon_audit import (
    ARCHIVE,
    CFG,
    PRIOR,
    STEP,
    Buffer,
    Recorder,
    checkpoint,
    observe,
    read,
    target,
)
from experiments.root_audit import clone
from namp import fine, policy
from namp.planner import Planner
from namp.training import training_session

from .flight_trials import verify_csv
from .horizon_paths import CODES, advance, horizon, snap, supported


def replay(item):
    g, c, a = item["stream"], int(item["case"]), int(item["cmd"])
    j = CODES.index(a)
    src = read(target(PRIOR, g, c))
    ref = src["test"]["independent"][j]
    env = Buffer(c)
    p = Planner(env, CFG)
    p.memory = Recorder()
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=checkpoint(g)) as (info, _),
    ):
        assert info["before"]["state_sha256"] == src["main"]["source"]
        p.branch += 1
        for step in src["main"]["steps"][: STEP - 1]:
            d = p.plan()
            assert list(d.action) == step["action"]
            p.execute(d)
            assert env.s.tolist() == step["state"]
        observe(p)
        s = clone(p)
        calls = env.calls
        build = fine.build

        def force(planner, root):
            planner.root_target = planner.actions[j]
            return build(planner, root)

        with (
            patch.object(fine, "build", force),
            patch.object(policy, "next_root_action", lambda *args: None),
        ):
            d, r = observe(s)
        assert s.boundary.env.calls - calls == ref["calls"]
        assert abs(d.candidates[j][1] - ref["logs"][-1]["rows"][j]["score"]) < 1e-12
    frame = s.boundary.frame
    graphs = r["graphs"][-1]
    src = tuple(map(int, env.s))
    levels = [horizon(graphs[: k + 1], frame, src) for k in range(4)]
    f = levels[0]
    assert f["fail"] == 0 and f["first"] == a and f["raw"] == int(item["depth"])
    graph = graphs[0]
    rows = {tuple(graph["points"][i]): (d, u, edges) for i, d, u, _, edges in graph["rows"]}
    state = src
    track = []
    cause = "end"
    mismatch = ""
    for layer in range(1, f["raw"] + 1):
        key = snap(frame, state)
        if key not in rows or rows[key][0] != layer:
            cause = "outside"
            break
        _, u, edges = rows[key]
        y = advance(state, u)
        if not supported(edges, snap(frame, y), env.event(y)):
            cause = "missed_terminal" if env.event(y) else "missing_successor"
            mismatch = "/".join(map(str, y))
            break
        track.append(u)
        state = y
    assert len(track) == f["direct"]
    return dict(
        case=c,
        stream=g,
        cmd=a,
        latest=int(item["latest"]),
        raw=f["raw"],
        direct=f["direct"],
        L1=levels[1]["direct"],
        L2=levels[2]["direct"],
        L3=levels[3]["direct"],
        start="/".join(map(str, src)),
        prefix="/".join(map(str, track)),
        last_state="/".join(map(str, state)),
        cause=cause,
        unsupported=mismatch,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    args = p.parse_args()
    with (PRIOR / "horizon.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if not int(r["optimal"]) and float(r["risk"]) >= 0.5 and float(r["fail"]) == 0
        ]
    assert len(rows) == 31
    with get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(replay, rows, chunksize=1)
    verify_csv(args.folder, "revisit", results, args.pack)
    print("cases", len(results))

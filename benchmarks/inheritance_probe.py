"""只读重跑冷启动 C 组最后同档接触失败的案例，记录逆向改选现场。"""

import argparse
from math import sqrt
from pathlib import Path
from unittest.mock import patch

from experiments import inheritance_audit as study
from namp import policy, uncertainty
from namp.training import _digest

from .flight_trials import verify_csv
from .horizon_paths import CODES, ENV, advance, tables
from .inheritance_paths import data


def probe(folder, row):
    g, c = row["stream"], int(row["case"])
    ref = next(
        r
        for r in study.read(folder / f"batch_{(c - 166101) // 4:02}.json.gz")
        if (r["case"], r["stream"], r["arm"]) == (c, g, "C")
    )
    z = ref["audits"][0]
    state = advance(tuple(z["state"]), study.command(z["action"]))
    _, late, safe = tables()
    mem = study.Ledger()
    backup0 = uncertainty.backup
    choices = []

    def record(graph, i, cfg, decay, local=False):
        if (
            local
            or graph.source_exp is not None
            or len(mem.logs) + 1 != int(row["last"])
            or i not in mem.chain["paths"][1]
        ):
            return backup0(graph, i, cfg, decay, local)
        q = uncertainty.estimates(graph, i, cfg, decay)
        forward = int(mem.chain["selected"][i])
        for j, r in enumerate(graph.rows[i]):
            cmd = study.command(r.action)
            idx = CODES.index(cmd)
            std = sqrt(uncertainty.variance(graph, i, j, cfg, decay))
            missing = policy.unassigned_mass(graph, i, r)
            score = float(q[j]) - cfg.risk_weight * std
            choices.append(
                dict(
                    case=c,
                    stream=g,
                    it=int(row["last"]),
                    x=state[0],
                    y=state[1],
                    j=j,
                    cmd=cmd,
                    forward=int(j == forward),
                    q=float(q[j]),
                    std=std,
                    score=score,
                    missing=missing,
                    conservative=score - decay * missing,
                    possible=int(late[state][idx] is None),
                    survival=safe[state][idx] / 5 ** (ENV.limit - state[2]),
                )
            )
        selected = backup0(graph, i, cfg, decay, local)
        assert selected == max(range(len(choices)), key=lambda j: choices[j]["score"])
        assert choices[selected]["cmd"] == int(row["after"]) and choices[forward]["cmd"] == int(
            row["before"]
        )
        assert choices[selected]["possible"] == int(row["new_safe"]) and choices[forward][
            "possible"
        ] == int(row["old_safe"])
        alt = max(range(len(choices)), key=lambda j: choices[j]["conservative"])
        for j, v in enumerate(choices):
            v.update(selected=int(j == selected), alt=int(j == alt))
        return selected

    with (
        patch.object(study, "Ledger", lambda: mem),
        patch.object(uncertainty, "backup", record),
    ):
        result = study.run(g, c, "C")
    assert choices and _digest(result) == _digest(ref)
    return choices


def audit(folder, pack):
    rows = []
    for r in data(folder, "paths"):
        if int(r["case"]) < 168000 and float(r["hit"]) > 0:
            rows.extend(probe(folder, r))
    for r in rows:
        for k, v in r.items():
            if isinstance(v, float):
                r[k] = round(v, 12)
    verify_csv(folder, "probe", rows, pack)
    for k in ("forward", "selected", "alt"):
        group = [r for r in rows if r[k]]
        print(
            k,
            len(group),
            "unassigned",
            sum(r["missing"] > 0 for r in group),
            "safe",
            sum(r["possible"] for r in group),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=study.ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

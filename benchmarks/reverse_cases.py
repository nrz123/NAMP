"""用前向可达集合复核固定扰动下的首次不可恢复动作，并对同格误差分项。"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from experiments.reverse_audit import ARCHIVE, ARMS
from scenarios.shocks import Buffer

from .flight_trials import verify_csv
from .horizon_paths import CODES, ENV, advance
from .reverse_audit import csvrows, reference


def reachable(s, cmd, tape):
    candidates = {s}
    for t in range(s[2], ENV.limit):
        actions = (cmd,) if t == s[2] else CODES
        candidates = {
            z
            for state in candidates
            for a in actions
            if not ENV.event(z := advance(state, a, tape[t]))
        }
        if not candidates:
            return False
    return True


def cases(folder, pack):
    episodes = csvrows(folder, "episodes")
    timeline = csvrows(folder, "timeline")
    nodes = csvrows(folder, "nodes")
    nom = reference()[0]
    groups = []
    origins = []
    for arm in ARMS:
        sample = [r for r in episodes if r["arm"] == arm and r["tape"]]
        for r in sample:
            env = Buffer(int(r["case"]))
            tape = tuple(map(int, env.noise))
            s = (int(float(r["x"])), int(float(r["y"])), int(r["tape"]) - 1)
            assert not reachable(s, int(r["cmd"]), tape)
            assert int(r["cmd"]) != int(r["alternative"])
            for a in map(int, r["witness"].split("/")):
                s = advance(s, a, tape[s[2]])
                assert not ENV.event(s)
            assert s[2] == env.limit
            trace = [
                v
                for v in timeline
                if (v["arm"], v["stream"], v["case"]) == (arm, r["stream"], r["case"])
            ]
            assert sum(int(v["tape_lost"]) for v in trace) == 1
            assert all(
                int(v["tape_possible"]) == (int(v["step"]) <= int(r["tape"])) for v in trace
            )
        for key in ("tape", "nominal", "bad", "zero", "steps"):
            counts = Counter(r[key] for r in sample)
            for k, v in sorted(counts.items(), key=lambda z: int(z[0] or 0)):
                groups.append(dict(arm=arm, event=key, step=k, count=v))
        print(
            arm,
            "fail",
            len(sample),
            "early",
            min(int(r["tape"]) for r in sample),
            "mean",
            mean(int(r["tape"]) for r in sample),
            "7-10",
            sum(7 <= int(r["tape"]) <= 10 for r in sample),
            "lag",
            mean(int(r["steps"]) - int(r["tape"]) for r in sample),
            "causes",
            Counter(r["nom_cause"] for r in sample),
            Counter(r["zero_cause"] for r in sample),
        )
    for r in nodes:
        if not int(r["writer"]):
            continue

        def state(x, y):
            return int(float(r[x])), int(float(r[y])), int(r["step"]) + 1

        src = state("src_x", "src_y")
        target = state("target_x", "target_y")
        w, v = float(r["weight"]), float(r["writer_value"])
        storage = w * (v - max(nom[src]))
        alias = w * (max(nom[src]) - max(nom[target]))
        assert abs(alias + float(r["correction"])) < 1e-8
        assert abs(storage + alias - w * (v - max(nom[target]))) < 1e-8
        origins.append(
            dict(
                group=r["group"],
                case=r["case"],
                stream=r["stream"],
                step=r["step"],
                category=r["category"],
                different=r["different"],
                writer_gap=round(storage, 12),
                position_gap=round(alias, 12),
                total=round(storage + alias, 12),
            )
        )
    verify_csv(folder, "timing", groups, pack)
    verify_csv(folder, "origins", origins, pack)
    for category in ("all", "doomed", "error", "safe"):
        z = [
            r
            for r in origins
            if r["group"] == "new"
            and (category == "all" or r["category"] == category)
            and int(r["different"])
        ]
        if z:
            print(
                category,
                len(z),
                "position up",
                sum(r["position_gap"] > 1e-9 for r in z),
                "down",
                sum(r["position_gap"] < -1e-9 for r in z),
                "means",
                mean(r["writer_gap"] for r in z),
                mean(r["position_gap"] for r in z),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    cases(args.folder, args.pack)

"""探索性确定性基线。按代表动作原序短路搜索，不读取价值、环境方程或可行区间。"""

import argparse
import csv
from pathlib import Path

from scenarios.run import GROUPS


def exists(env, state, h):
    if not h:
        return True
    for a in env.actions:
        target = env.predict(state, a)
        if not env.event(target) and exists(env, target, h - 1):
            return True
    return False


def run(env, depth):
    for k in range(env.limit):
        fallback = None
        for a in env.actions:
            y = env.predict(env.s, a)
            if env.event(y):
                continue
            if fallback is None:
                fallback = a
            if exists(env, y, min(depth, env.limit - k) - 1):
                break
        else:
            a = env.actions[0] if fallback is None else fallback
        if env.event(env.step(a)):
            break
    return int(not env.event(env.s)), env.calls - env.steps, env.steps


def main(folder):
    with (folder / "short_only.csv").open(encoding="utf-8-sig") as file:
        cases = list(csv.DictReader(file))
    with (folder / "short_depth.csv").open("w", encoding="utf-8-sig", newline="") as file:
        out = csv.writer(file)
        out.writerow(["depth", "group", "case", "success", "calls", "steps"])
        for depth in range(1, 6):
            for g, (task, _) in GROUPS.items():
                results = []
                for row in cases:
                    if row["group"] != g:
                        continue
                    case = int(row["case"])
                    data = run(task(case), depth)
                    if depth == 2:
                        assert data == tuple(int(row[k]) for k in ("success", "calls", "steps"))
                    out.writerow([depth, g, case, *data])
                    results.append(data)
                print(depth, g, *map(sum, zip(*results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)

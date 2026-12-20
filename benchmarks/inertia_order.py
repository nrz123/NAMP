"""R146 补充描述性分析。按初态比较九个首动作的排序，避免把内部锚点评分当成任务回报。"""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.inertia_exact import values
from experiments.inertia import H, environment, group, read
from experiments.inertia_lane import ARMS, CASES, RESULT


def concordance(q, scores):
    """只看参考值严格不同的动作对。预测并列得半分，所有参考值相同时不定义。"""
    better, worse = np.where(q[:, None] > q[None, :])
    if not len(better):
        return None
    diff = scores[better] - scores[worse]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def audit(folder, pack):
    episodes = {a: read(folder / f"{a}.json.gz") for a in ARMS}
    rows = []
    for i, case in enumerate(CASES):
        env = environment(case)
        q, _ = values(env, H, "bound")
        row = dict(case=case, group=group(case))
        for arm, batch in episodes.items():
            assert batch[i]["case"] == case
            actions, scores = zip(*batch[i]["steps"][0]["candidates"][: len(q)])
            np.testing.assert_array_equal(actions, env.actions)
            row[arm] = concordance(q, np.asarray(scores))
            if arm == "base":
                row["base_mae"] = float(np.mean(abs(q - scores)))
        rows.append(row)
    verify_csv(folder, "order", rows, pack)
    for arm in (*ARMS, "base_mae"):
        obs = [row[arm] for row in rows if row[arm] is not None]
        print(arm, len(obs), mean(obs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULT)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)

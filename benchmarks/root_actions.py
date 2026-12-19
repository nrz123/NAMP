"""重算首次决策，比较训练前、训练后以及只交换首步粗化方向时的根动作评分。"""

import csv
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.continuation import RESULT, START, read
from experiments.direction_probe import force_first
from namp import Config
from namp.planner import Planner
from namp.training import training_session
from scenarios.navigation import DroneGates


def first_decision(group, row):
    source = RESULT if group == "after" else START
    expected = row["steps"][0]
    override = force_first(expected["path"]) if group == "swapped" else nullcontext()
    planner = Planner(
        DroneGates(row["case"], gate_anchor_peak=0.0),
        Config(paired_feedback=False, verify_unknown=True),
    )
    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "root.gz", source=source / "base.json.gz"),
        override,
    ):
        planner.branch += 1
        decision = planner.plan()
    assert decision.passes[0]["path"] == expected["path"]
    assert list(decision.action) == expected["action"]
    return decision


def compare():
    groups = ("before", "after", "swapped")
    trajectories = [read(RESULT / f"{name}.json.gz") for name in groups]
    for rows in zip(*trajectories, strict=True):
        assert len({row["case"] for row in rows}) == 1
        decisions = [first_decision(name, row) for name, row in zip(groups, rows)]
        # 仅比较相同的九个代表动作。拟合候选可能不同，原首选和执行动作按完整列表核对。
        all_scores = [dict(d.candidates) for d in decisions]
        actions = list(map(tuple, DroneGates.actions))
        for group, decision, scores in zip(groups, decisions, all_scores):
            yield dict(
                case=rows[0]["case"],
                group=group,
                count=len(scores),
                max_delta_q=max(abs(scores[a] - all_scores[0][a]) for a in actions),
                original=str(tuple(map(float, decision.verification["original"]))),
                chosen=str(tuple(map(float, decision.action))),
                root_value=decision.passes[-1]["after"],
                **{f"Q{a}": scores[a] for a in actions},
            )


if __name__ == "__main__":
    rows = list(compare())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

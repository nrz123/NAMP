"""从相同无人机初态只建第一条细链，检查增加格点预算后的扩散深度与成本。"""

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.navigation import ARCHIVE, TASKS
from namp import FixedConfig as Config
from namp import fine
from namp.graph import FAIL
from namp.planner import Planner
from namp.training import training_session


def measure(case, factor):
    env = TASKS["drone"](case)
    cfg = Config(
        paired_feedback=False, budget=14 * factor, budget_cap=18 * factor, verify_unknown=True
    )
    planner = Planner(env, cfg)
    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "probe.gz", source=ARCHIVE / "drone.json.gz"),
    ):
        # 不选方向、不实际执行、不结算窗口，读入的 C 和树保持不变。
        start = env.calls
        _, graph, chain = fine.build(planner, planner.boundary.root())
        events = chain["events"]
        return dict(
            case=case,
            budget=cfg.budget,
            cap=cfg.budget_cap,
            nodes=graph.n,
            depth=len(chain["layers"]) - 1,
            graph_exit=sum(p for target, p in events.items() if target[0] == "unknown"),
            failed=events[FAIL],
            calls=env.calls - start,
        )


if __name__ == "__main__":
    writer = None
    for factor in (1, 4, 16):
        for case in range(132009, 132017):
            row = measure(case, factor)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()

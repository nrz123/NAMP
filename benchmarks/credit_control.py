"""只恢复旧 C，复查 R137 首步粗化路径发生变化的留出初态。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.continuation import combine, read
from experiments.credit import ORIGIN, PAIRED
from namp.planner import Planner
from namp.training import _save, training_session
from scenarios.navigation import DroneGates


def first_gate(case, source, work):
    env = DroneGates(case, gate_anchor_peak=0.0)  # R137 固定旧评分
    planner = Planner(env, PAIRED)
    steps = []
    with training_session(planner, work, source=source):
        for i in range(5):
            if i % planner.c.window == 0:
                planner.branch += 1
            decision = planner.plan()
            event = planner.execute(decision)
            steps.append(
                dict(
                    action=list(decision.action),
                    path=decision.passes[0]["path"],
                    state=env.s.tolist(),
                )
            )
            if event:
                break
    return dict(case=case, steps=steps, gate1=int(event == 0))


def control(folder):
    before, after = [read(folder / f"{name}.json.gz") for name in ("before", "after")]
    mixed = combine(read(ORIGIN / "base.json.gz"), read(folder / "base.json.gz"))
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "mixed.json.gz"
        _save(source, mixed)
        for old, new in zip(before, after, strict=True):
            assert old["case"] == new["case"]
            if old["steps"][0]["path"] != new["steps"][0]["path"]:
                yield first_gate(old["case"], source, Path(tmp) / "work.gz")


if __name__ == "__main__":
    folder = ORIGIN.parent / "navigation137"
    rows = list(control(folder))
    assert rows == read(folder / "tree_only.json.gz")
    print("旧 C 配新树，第一门通过", sum(r["gate1"] for r in rows), "/", len(rows))

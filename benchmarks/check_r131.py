"""从 R131 的只读起点逐案例回放，核对逐步决策及训练状态。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from namp import Config, run_episode
from scenarios.run import ARMS, GROUPS, ROOT, STREAMS


def check_result(path, arm, result, ref):
    # JSON 存档将动作元组编码为列表。只比较决策与学习结果，建图计数单列。
    row = json.loads(json.dumps(result))
    if arm == "baseline":
        # 历史基线没有复核字段。确认本次也没有复核，再对齐格式。
        for window in row["windows"]:
            for step in window["steps"]:
                log = step.pop("verification")
                if log["calls"] or log["checks"] or log["original"] != step["action"]:
                    raise AssertionError("unexpected baseline verification")
    for key in ("steps", "score", "event", "precision", "calls", "windows"):
        if row[key] != ref[key]:
            raise AssertionError(f"{path.name} differs in {key}")
    for key in ("before", "after"):
        if row["training"][key] != ref["training"][key]:
            raise AssertionError(f"{path.name} training differs {key}")


def replay(arm, first_only=False):
    count = steps = calls = old_models = models = 0
    seconds = 0.0
    for group, (task, _) in GROUPS.items():
        for series, seed in STREAMS.items():
            folder = ROOT / "paired131" / arm / group / series
            (source,) = (ROOT / "history/R130" / group).glob(f"{series}_*.json.gz")
            config = Config(seed=seed, **ARMS[arm])
            files = sorted(folder.glob("*.json"))
            if not files:
                raise FileNotFoundError(folder)
            with TemporaryDirectory() as tmp:
                for path in files[:1] if first_only else files:
                    ref = json.loads(path.read_bytes())
                    env = task(ref["case"])
                    start = perf_counter()
                    result = run_episode(env, Path(tmp) / "state.gz", config, source=source)
                    seconds += perf_counter() - start
                    check_result(path, arm, result, ref)
                    count += 1
                    calls += result["calls"]
                    steps += result["steps"]
                    old_models += ref["metrics"]["abstract_models_built"]
                    models += result["metrics"]["abstract_models_built"]
            print(f"{group}/{series} 已核对，累计 {count} 个案例", flush=True)
    if count != (9 if first_only else 60):
        raise AssertionError(f"incomplete reference set ({count})")
    print(f"{steps} 步，{calls} 次动力学调用，粗图 {old_models} → {models}，耗时 {seconds:.2f} 秒")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="check")
    parser.add_argument("--first-only", action="store_true")
    replay(**vars(parser.parse_args()))

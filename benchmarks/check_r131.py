"""从 R131 的只读起点逐案例回放，核对逐步决策及训练状态。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.checkpoint import align_legacy_windows, compare_final
from namp import Config, run_episode
from scenarios.run import ARMS, GROUPS, ROOT, STREAMS


def check_result(path, arm, result, ref, previous, strict_digest):
    # JSON 存档将动作元组编码为列表。只比较决策与学习结果，建图计数单列。
    row = json.loads(json.dumps(result))
    align_legacy_windows(row["windows"])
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
    training = row["training"]
    if not training["loaded"] or training["before"] != previous:
        raise AssertionError(f"{path.name} lost the previous training state")
    # C 更新的末位舍入会改变两个摘要。树摘要、各项计数和窗口记录仍逐例严格核对。
    for key in ("before", "after"):
        for field, expected in ref["training"][key].items():
            if not strict_digest and field in ("c_sha256", "state_sha256"):
                continue
            if training[key][field] != expected:
                raise AssertionError(f"{path.name} training differs {key}/{field}")
    return training["after"]


def replay(arm, first_only=False, strict_digest=False):
    max_error = 0.0
    count = steps = calls = old_models = models = 0
    seconds = 0.0
    for group, (task, _) in GROUPS.items():
        for series, seed in STREAMS.items():
            folder = ROOT / "paired131" / arm / group / series
            (source,) = (ROOT / "history/R130" / group).glob(f"{series}_*.json.gz")
            config = Config(paired_feedback=False, seed=seed, gaussian_sigma=1 / 6, **ARMS[arm])
            files = sorted(folder.glob("*.json"))
            if not files:
                raise FileNotFoundError(folder)
            previous = json.loads(files[0].read_bytes())["training"]["before"]
            with TemporaryDirectory() as tmp:
                work = Path(tmp) / "state.gz"
                for path in files[:1] if first_only else files:
                    ref = json.loads(path.read_bytes())
                    env = task(ref["case"])
                    start = perf_counter()
                    result = run_episode(env, work, config, source=source)
                    seconds += perf_counter() - start
                    previous = check_result(path, arm, result, ref, previous, strict_digest)
                    count += 1
                    calls += result["calls"]
                    steps += result["steps"]
                    old_models += ref["metrics"]["abstract_models_built"]
                    models += result["metrics"]["abstract_models_built"]
                if not first_only:
                    archive = ROOT / "paired131" / arm / "models" / group / f"{series}.json.gz"
                    error = compare_final(
                        work,
                        archive,
                        previous["state_sha256"],
                        ref["training"]["after"]["state_sha256"],
                    )
                    max_error = max(max_error, error)
            print(f"{group}/{series} 已核对，累计 {count} 个案例", flush=True)
    if count != (9 if first_only else 60):
        raise AssertionError(f"incomplete reference set ({count})")
    if not first_only:
        print(f"各训练流 C 末态最大绝对误差 {max_error:.3g}")
    print(
        f"{steps} 步，{calls} 次动力学调用，粗图 {old_models} → {models}，耗时 {seconds:.2f} 秒"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="check")
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument(
        "--strict-digest", action="store_true", help="额外要求历史 C 及整份存档的摘要完全相同"
    )
    replay(**vars(parser.parse_args()))

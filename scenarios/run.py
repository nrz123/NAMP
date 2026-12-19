"""从现有训练快照连续运行储罐任务。"""

import argparse
import json
from pathlib import Path

from namp import Config, run_episode

from .tanks import Dual, PeakTank

ROOT = Path(__file__).resolve().parents[1]
# series 区分独立训练流，group 区分场景，arm 区分对照实验设置。
# 同一组内的不同初态 case 可依次复用同一份 C 和 PUCT。
STREAMS = {"main": 73, "rep2": 311, "rep3": 907}
GROUPS = {"single": (PeakTank, 133000), "regular": (Dual, 233000), "low": (Dual, 433000)}
# 每组只写相对 Config 默认值的改动。check 打开复核，sampling 降低采样上限。
ARMS = {
    "baseline": {},
    "check": {"verify_unknown": True},
    "economy": {"verify_unknown": True, "sample_cap": 7},
    "sampling": {"sample_cap": 7},
}


def run(group, series, case, work, arm=None):
    """显式选分支时读 R131 各组末态。arm=None 兼容历史复现入口。"""
    _, base = GROUPS[group]
    if case is None:
        case = base + (3000 if arm else 2000) + list(STREAMS).index(series) * 100
    if arm is None:
        (source,) = (ROOT / "checkpoints" / group).glob(f"{series}_*.json.gz")
    else:
        source = ROOT / "paired131" / arm / "models" / group / f"{series}.json.gz"
        work = Path(work) / arm
    # path 是后续持续写入的工作存档。只有它还不存在时才从 source 开始。
    path = Path(work) / group / f"{series}.json.gz"
    return run_case(group, series, case, path, source, arm)


def run_case(
    group, series, case, path, source, arm=None, *, gaussian_sigma=None, paired_feedback=True
):
    """命令行和批量实验共用的场景适配层。到达期限算成功是储罐任务的规则。"""
    task, _ = GROUPS[group]
    if task is Dual and (case >= 324000) != (group == "low"):
        raise ValueError("Dual cases >= 324000 belong to the low group")
    # 创建新的物理初态。更换初态时保留该训练流的规划经验。
    env = task(case)
    options = {} if arm is None else ARMS[arm]
    config = Config(
        seed=STREAMS[series],
        gaussian_sigma=gaussian_sigma,
        paired_feedback=paired_feedback,
        **options,
    )
    result = run_episode(env, path, config, source=source)
    # 储罐的 event=0 只说明当前安全。走满期限仍安全，才在实验结果中记为成功。
    status = env.event(env.s) or int(env.steps == env.limit)
    return dict(group=group, series=series, case=case, status=status, arm=arm, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--arm", choices=ARMS, default="check")
    parser.add_argument("--series", choices=STREAMS, default="main")
    parser.add_argument("--case", type=int)
    parser.add_argument("--work", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    result = run(**vars(args))
    info = result["training"]
    name = f"{args.series}_{result['case']}_{info['after']['branches']}.json"
    report = args.work / args.arm / args.group / name
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"status={result['status']} steps={result['steps']} score={result['score']:.4f}")
    for key in ("branches", "c_updates", "visits"):
        print(f"{key}: {info['before'][key]} -> {info['after'][key]}")
    print(report)


if __name__ == "__main__":
    main()

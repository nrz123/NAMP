"""用已有 C 和 PUCT 重放案例 435100，演示一次真实动作的产生过程。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from namp import Config, run_episode

from .run import ROOT, STREAMS
from .tanks import Dual


def main():
    env = Dual(435100)
    config = Config(seed=STREAMS["rep2"], verify_unknown=True)
    (source,) = (ROOT / "history/R130/low").glob("rep2_*.json.gz")
    print("初始状态", env.s)
    # 这是 R131 当时的起点。演示写入独立临时目录，退出时清理。
    with TemporaryDirectory() as work:
        result = run_episode(env, Path(work) / "demo.gz", config, source=source)

    window = result["windows"][0]
    step = window["steps"][0]
    print("初始格长", result["precision"])
    print("第一步的粗化指数", step["passes"][0]["path"])
    for n, item in enumerate(step["passes"], 1):
        print(
            f"迭代 {n}  搜索方向 {item['search']}  各尺度节点 {item['nodes']}"
            f"  根价值 {item['before']:.6f} → {item['after']:.6f}"
        )
    for action, q in step["candidates"]:
        print(f"候选 {action[0]: .7f}  Q = {q:.6f}")
    check = step["verification"]
    print(f"原动作 {check['original'][0]}，未赋值后继概率 {check['unknown']:.0%}")
    print("复核记录（候选下标从 0 开始）", check["checks"])
    print("实际执行", step["action"][0], "后继状态", step["state"])
    print(f"首个窗口共 {len(window['steps'])} 步，回报 {window['branch_reward']:.6f}")
    print("演示已完成，正式存档保持不变。")


if __name__ == "__main__":
    main()

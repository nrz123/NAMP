"""用已有 C 和 PUCT 重放案例 435100，演示一次真实动作的产生过程。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from namp import Config, run_episode

# PyCharm 用模块名 scenarios.walkthrough 启动，工作目录选项目根目录。
# 开头的点表示从同一个包 scenarios 中导入，直接运行文件会丢失包信息。
from .run import ROOT, STREAMS
from .tanks import Dual


def main():
    # 断点 1  先执行这一行，再展开 env.s 看两罐液位和相位。
    # 435100 是初始化场景的随机种子。下面的 rep2 则指定规划器的训练流。
    env = Dual(435100)
    # 开启执行前复核。比较本轮原选择和执行结果。
    config = Config(seed=STREAMS["rep2"], verify_unknown=True)
    # 左侧的逗号要求恰好匹配一份快照，防止缺失或选错一组 C 和 PUCT 参数。
    (source,) = (ROOT / "history/R130/low").glob("rep2_*.json.gz")
    print("初始状态", env.s)
    # 这是 R131 当时的起点。演示写入独立临时目录，退出时清理。
    with TemporaryDirectory() as work:
        # 断点 2  按 F7 进入 namp/episode.py。按 F8 则跑完整个案例，返回日志。
        result = run_episode(env, Path(work) / "demo.gz", config, source=source)

    # 日志按窗口 → 真实动作 → 完整价值迭代分层。下面只展开第一步。
    # 本例第一个窗口有 4 步，每步各做 3 轮迭代。
    window = result["windows"][0]
    step = window["steps"][0]
    print("初始格长", result["precision"])
    print("第一步的粗化指数", step["passes"][0]["path"])
    # 比较三轮的 search、nodes 和根价值。每轮都重新选择 path。
    for n, item in enumerate(step["passes"], 1):
        print(
            f"迭代 {n}  搜索方向 {item['search']}  路径 {item['path']}  各尺度节点 {item['nodes']}"
            f"  根价值 {item['before']:.6f} → {item['after']:.6f}"
        )
    # 动作是一个向量。双罐只有一个控制量，所以取 action[0] 就能看泵的分流。
    for action, q in step["candidates"]:
        print(f"候选 {action[0]: .7f}  Q = {q:.6f}")
    # checks 中的 3、4 分别对应上面从 0 编号的第 4、5 个候选。
    # witness 表示找到一个下一步也安全的代表动作，这一步只执行 step['action']。
    check = step["verification"]
    print(f"原动作 {check['original'][0]}，未赋值后继概率 {check['unknown']:.0%}")
    print("复核记录（候选下标从 0 开始）", check["checks"])
    print("实际执行", step["action"][0], "后继状态", step["state"])
    print(f"首个窗口共 {len(window['steps'])} 步，回报 {window['branch_reward']:.6f}")
    if window["pair"]:
        pair = window["pair"]
        print("抽查步、完整迭代、粗化级别", pair["step"], pair["iteration"], pair["level"])
        print("原方向与备选方向", pair["direction"], pair["alternative"])
        print("两路得分与成对优势", pair["actual"], pair["baseline"], pair["advantage"])
    print("演示已完成，正式存档保持不变。")


if __name__ == "__main__":
    main()

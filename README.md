# NAMP 1.3.2 · 神经网络引导的多尺度马尔可夫链规划

[从一次决策读懂 NAMP](READING.md) 用双罐案例 435100 解释建链、锚点、精度扩张、价值回传与真实轨迹反馈。建议在项目根目录用 Python 3.12 运行。演示从已有 C 和 PUCT 快照起步，只在临时目录写入。

```bash
python -m pip install -r requirements-replay.txt
python -m scenarios.walkthrough
```

- [namp](namp/) 提供通用算法。公共接口为 `Environment`、`Config` 和 `run_episode`。单独安装 `pip install .` 只安装这一层。
- [scenarios](scenarios/) 定义储罐动力学、锚点、任务评分、成功条件与存档位置。
- [experiments](experiments/) 组织多条训练流和对照实验。[benchmarks](benchmarks/) 核对历史结果。[tests](tests/) 包含独立于储罐的一维任务。

本次重构将方向评分与粗图构造分开，仅为选中的方向建图。采样证据集中在 `sampling.py`，同一步内复用只读转移行和相同 Q 输入的拟合结果。原有储罐存档可直接接续。自定义任务接续旧存档的方法见阅读指南。

## 重构核对

```bash
python -m unittest discover -s tests -v
python -m benchmarks.check_r131 --first-only
python -m benchmarks.check_r131
```

加 `--first-only` 只核对每条训练流的首例。完整核对默认重放 R131 的 check 组，比较每步决策日志、环境结果、动力学调用次数及每例前后的训练状态摘要。可用 `--arm` 指定其他组。历史 baseline 缺少复核日志，脚本先确认本次未调用复核且动作未被复核改动，再比较其余字段。复现时建议按下文设置单线程和哈希种子。

在同一环境下，旧版 `14703db` 与本版分别从九份 R130 快照运行一次 check 组。60 个案例共 654 步，以上核对项一致。两版动力学调用均为 403,162 次，粗图构建从 11,032 次降至 5,800 次。单线程累计 `run_episode` 耗时分别为 131.18 秒和 69.66 秒，含存档读写。该数字只描述本次重放，未测其他硬件或任务。

## R131 实验背景

R131 在 R130 的基础上增加可关闭的确定性两步复核。主对照组 check 只改最终执行动作的复核，原有价值更新、锚点、精度扩张、方向融合、重新建链和多步反馈保持原样。另设两组减少采样，检验预算影响。结果与限制见 NAMP_R131_实验报告.md。

## 继续训练

进入工程根目录。三条命令分别运行一个新案例。

```bash
python -m pip install -r requirements-replay.txt
python -m scenarios.run single --series main --case 136000
python -m scenarios.run regular --series rep2 --case 236100
python -m scenarios.run low --series rep3 --case 436200
```

命令行默认 --arm check。可选 baseline、check、sampling、economy。首次运行读 paired131/<组>/models/<任务>/<流>.json.gz，后续优先加载 runs/<组>/<任务>/<流>.json.gz。各组的 C 和 PUCT 独立延续，原始存档保持只读。默认案例编号是固定示例，再次运行新初态时请换 --case。每个新案例初始化任务环境，跨案例继承 C、树、历史方向和计数。

直接调用 Python 接口 scenarios.run.run 时显式传 arm="check" 可从同一分支接续。省略 arm 保持 R130 复现入口的兼容性。通用模块 namp.Config 的 verify_unknown 默认关闭，启用时要求精确确定性动力学，不能搭配 use_b=True。算法代码没有储罐方程或未来可行性计算。

## 核查与复现

```bash
python -m unittest discover -s tests -v
python -m experiments.report131 paired131
python -m experiments.diagnose131 paired131
python -m experiments.short_depth paired131
```

后三条命令只重建配对汇总、离线诊断和独立对照表，不写训练参数。完整重跑用全新输出目录，单线程数值库与固定哈希种子便于复现。

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.paired replay131 baseline
python -m experiments.paired replay131 check
python -m experiments.paired replay131 sampling
python -m experiments.paired replay131 economy
python -m experiments.report131 replay131
python -m experiments.diagnose131 replay131
python -m experiments.short_depth replay131
```

各流起点为 history/R130 下九份快照，启动时不清树。每一组都按低液位双罐、常规双罐、单罐的顺序运行，各任务三条流独立。运行时间字段包含存档和进程调度开销，不用于性能比较。核查脚本以案例号、转移、调用量、反馈计数及参数摘要为准。

## 文件说明

- namp/policy.py 的 unassigned_mass 和 verify_execution 负责区分未赋值与显式零值，并在必要时查询确定性模型。
- paired131/pairs.csv 每行一个初态，含四组结果。loss_step 从 1 开始，0 表示未发生可行到不可行的转变，也可能初态已不可行。rescued 与 harmed 按单步改变前后的可行性计数。
- paired131/losses.csv 记录每个可避免失败案例首次丧失可行性的动作。horizon 从该动作计起，数值为再也无法安全完成的最短步数。原版首批运行未保存 verification 字段，空值代表没有记录，checked 在原版恒为假。
- paired131/short_only.csv 与 short_depth.csv 为独立的短视搜索结果，深度 2 的两套实现已逐案例核对。
- paired131/states.json 与 summary.json 分别记录模型摘要、分组统计。四个分支各含 60 份逐步日志和 9 份训练末态。
- results、checkpoints、history、R129.md、R130.md 保留历史复现材料。experiments.train 和 experiments.audit 属于 R130 复现，日常续训使用 scenarios.run。

# NAMP R131 · 未赋值后继的执行前复核

本版在 R130 的基础上增加可关闭的确定性两步复核。主对照组 check 只改最终执行动作的复核，原有价值更新、锚点、精度扩张、方向融合、重新建链和多步反馈保持原样。另设两组减少采样，检验预算影响。结果与限制见 NAMP_R131_实验报告.md。

## 继续训练

建议 Python 3.12。解压到新目录，进入工程根目录。三条命令分别运行一个新案例。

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

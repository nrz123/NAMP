# R205 实验和复现说明

[主要结果](README.md) · [R204 设计依据](../portability204/README.md) · [训练](../experiments/flight205.py) · [测试](../experiments/flight205_run.py) · [固定尺度](../experiments/flight205_fixed.py) · [独立回放](../benchmarks/flight205.py) · [按原动作计时](../benchmarks/flight205_ordered.py)

## 环境和预算

使用 R203 的 [Flight](../scenarios/flight203.py) 和 MuJoCo 3.3.7 六自由度刚体。状态含位置、姿态、线速度、角速度共 12 维。每次控制 6 个 0.025 秒积分步，最多 16 次控制。实际执行时叠加预先按种子生成的风扰，规划时不读取未来风扰。到目标中心 0.45 米以内成功。水平半径达到 5 米、绝对高度达到 1 米、横滚俯仰向量长度达到 0.75 或偏航绝对值达到 1 时失败，失败优先。无中间奖励，超时单列。

| 任务 | 距离 | 初始条件 |
|---|---:|---|
| near / middle / forward | 1.2 / 2.4 / 3.6 米 | 朝目标 1.6 米/秒，带初始扰动 |
| still | 3.6 米 | 线速度和角速度清零 |
| cross / reverse | 3.6 米 | 横向或反向 1.6 米/秒 |
| farther | 4.5 米 | 顺向，带初始扰动 |

沿用 [CONFIG 和 setup](../experiments/flight197.py)。17 个候选动作，深度上限 12，格点预算 8、上限 10，3 次常规价值迭代，另有 1 次根迭代。最多细层加 3 个粗层，最大精度指数 3，搜索预算 5，融合系数 0.5，跨尺度衰减 0.9。保留自循环删除、近邻外推、稀疏 C 网络、PUCT、区域价值继承、粗到细回传、根动作加权融合。直接调用真实仿真动力学，不启用 B、格内采样或粗层回补。

每次规划上限 4,000 次真实动力学查询和 1.5 秒进程 CPU，首次计入 57 次冷启动查询和规划器初始化。训练、训练分支、正式决策、独立诊断均逐次检查。剩余预算不转给其他决策。统计在线控制成本时计入实验适配器，保护组使用逐点区域查询，原版可走批量路径。加载存档、写盘、事后物理核验与画图不计在线控制成本。离线诊断不写回规划器。记录的 CPU 为本次运行观测量，跨机器重跑会变化。

## 训练和配对

从 R204 的 A、B 完整存档分别接续，不重置 C 和 PUCT。训练种子 205001–205070，奇数 A、偶数 B，每流各任务 5 次。训练统一沿用原中心判定，优先比较首轮首次粗化，按实际轨迹与共同扰动复测反馈更新。两种试验规则均未单独优化。校验逐回合的前后状态摘要、分支、树访问、权重更新数、实际和复测轨迹。

测试用新种子 205201–205264，每种子七个任务。各组复制同流同一份冻结存档，共用初态和风扰，跨任务不写回。每个种子和任务轮换运行组顺序。

| 组 | 判定与差异 |
|---|---|
| fine | 仅将最大尺度数设为 1 |
| base | 原版全流程，粗格中心判定 |
| root | 真实当前状态未终止时，忽略粗起点中心给出的失败判定 |
| guard | 在 root 上对满足下述证据的后继粗格暂时取消中心失败 |
| root_mask / guard_mask | 在相应组上，只有存在其他候选时才屏蔽纯 DEAD 候选，保留混合行和全部停止的组 |
| pre_base / pre_root / pre_guard | 以 R204 冻结存档重复对应三组，其余六组使用 R205 续训后存档 |

**后继格证据。** 每轮在第一次需要粗尺度判定时，取已建细图的状态与已求值动作对应的真实动力学后继，按句柄去重。沿当前扩张路径逐次投影，以偏移和格宽汇总每格普通、成功和失败计数。只对中心判负、至少一个普通状态且没有失败样本的后继格取消负吸收。缺证据、只有正样本或出现任意失败样本时保持中心判定。正锚点、细层与显式真实终止保持原样。不增加采样，不读取将来实际轨迹。每次重建独立计算，不跨路径和迭代沿用判定。该规则只表明有局部支持，无法保证整个格子安全。

主对比 guard 减 root。另看带屏蔽的对应对比、原版、仅细层及续训前后。按 A、B 分层，在各自 32 个种子内有放回抽样，每个种子的七项任务整体抽取，种子 205、10,000 次百分位区间。任务及子集分析未做多重比较校正。original 是原近中远三档，long 包括所有至少 3.6 米的起点，fine_miss 按续训后独立纯细层首决策未触达划分，blocked 按续训后原版首决策至少一次粗起点负吸收划分。这些子集有重叠。

## 同状态诊断与时间口径

1. **固定首次全维翻倍。** C 和 PUCT 照常运行，仅替换第一次选出的方向，完整执行一次决策，取第一轮前两层。旧例使用 R204 对照当时的 R203 父存档，新例使用 R204 父存档。所有组细图完全相等。A→A→C 指前两次细层普通移动投影到同一个 A 后离开到 C，两个字母均表示完整 12 维格点。以 root_mask 第一条主边指向 C 且判失败定义阻断子集，其他组沿用同一名单。
2. **固定整套精度路径。** 对每个新起点在续训后 root 的副本上切换到 guard。每次方向搜索后用 root 记录的累计精度指数约束方向，核对完整序列。后续轮允许价值和细图改变。只重放首决策，实际闭环各组自主重选。
3. **按原细层动作计时。** 逐次投影参考细链，压缩连续重复格。首个不同格的到达时刻减上一个离格时刻就是这次离格时长。重复原细链的逐步指令和风扰，每个中间停留、离格和未终止条件都应吻合。只给连续匹配到最后一次确认离格的时间记分。末尾没有离格的停留不计入。固定首次和锁定各轮均用同一参考细链。仅当至少一次离格、全段普通移动连同尾部停留都经物理核验、粗链匹配全部离格且另有普通格时，才在剩余时间保持下一条粗边的代表动作，检查能否真实到达该新格。这个附加检验不参与规划。
4. **按粗边代表动作计时。** 各链从同一物理初态出发，每条主边的代表动作保持至第一次离格、终止或超时。必须完整格坐标与事件同时一致，首次不符即停止，该次等待不给分。best_span 取首决策各轮各尺度最大连续匹配物理步数，best_one 还要求每条边用时恰为一步。最长前缀是可观察上限，允许匹配的终止事件，不意味着控制器实际执行了该链。best_reach 只度量预测格中心到目标的最大接近量，未要求全部经过物理核验。
5. **价值回传。** 严格触达要求有非起点粗层正命中，排除任一轮细层正命中、已求值动力学后继或其细格中心正命中及粗层起点正命中。在此类首决策的副本上将粗区域正价值置零，保留吸收和真实终止，允许方向重选。最大绝对分量差超过 1e-9 判 Q 或根价值变化，超过 1e-6 判动作变化。该检验涉及所有正粗锚点，不能归因给单条路径，也不提供唯一最优指令标签。

## 结果文件

- [主表](summary.csv)、[配对差与区间](paired.csv)、[A 流](flights_a.csv)、[B 流](flights_b.csv) 以实际飞行为单位。strict 是全程严格触达的决策数，initial_strict 是首决策数。success、unsafe、timeout 为互斥计数。
- [机制汇总](mechanism.csv) 中 old 和 fixed 分指旧样本和新样本的固定首次翻倍，带 blocked_c 后缀表示相应阻断子集。adaptive 与 uniform 按自主扩张的相邻尺度对计数。后者仅取恰好全维翻倍的对，不能当独立飞行。
- [阻断案例](patterns.csv)、[代表动作离格耗时](durations.csv)、[逐边顺序动作](exits.csv)、[共用参考细链汇总](ordered.csv)、[各组自身的分层投影](depths.csv)。ordered 中 1、2、3 按锁定 root 的路径累计，confirmed_time 为匹配离格累计物理步数，tested 为可验证域外下一跳的条数，extra_confirmed 为其中通过条数。
- [安全边界](safety.csv) 为事后配对分解。before 和 after 给出参考与试验组的终局。horizontal、height、tilt 和 yaw 分别表示水平半径、高度、横滚俯仰与偏航越界，同时越界以加号连接，每对只计一次。
- [方向锁定](locked.csv)、[价值干预](credit.csv)、[传播计数](propagation.csv)。through 为至少一条主路径经过放行后继，consecutive 为连续经过两个，verified 表示代表动作回放也匹配，via_goal 表示记录的最早正命中高概率路径曾经过放行格。传播表各项为起点数。
- [训练](training.csv)、[反馈](feedback.csv)、[诊断开销](audit_cost.csv)、[旧例存档](historical.json.gz)、[逐种子存档](trials/)、[A](a/) 与 [B](b/) 续训数据。诊断开销包括固定实验、首决策复制、锁定和置零，套用相同单次上限。

## 复核与重跑

在仓库根目录使用 Linux、Python 3.12，图形字体为 Noto Sans CJK JP。仅核验存档时不用重新训练。不要用 Python 的 -O 选项关闭断言。

```bash
python -m pip install -r requirements-replay.txt mujoco==3.3.7 matplotlib==3.10.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python -m unittest discover -s tests -v
python -m benchmarks.flight205
python -m benchmarks.flight205_ordered
python -m benchmarks.flight205_safety
python -m benchmarks.flight205_plot
```

完整重跑请选空目录。可降低 workers 控制并发内存。每组分片会跳过已写出的记录，请勿复用其他版本的目录。正式运行中两流各完成 32 回合后训练进程意外退出，使用 --resume 从已核对的完整存档各补 3 回合，未放宽预算。未提交的中断计算不计入正式训练开销。

```bash
python -m experiments.flight205 runs/205
python -m experiments.flight205_run runs/205/raw --root runs/205 --arms pre_base pre_root pre_guard --workers 6
python -m experiments.flight205_fixed runs/205/raw --root runs/205 --history --workers 6
python -m experiments.flight205_fixed runs/205/raw --root runs/205 --workers 6
python -m experiments.flight205_run runs/205/raw --root runs/205 --arms fine base root guard root_mask guard_mask --workers 8
python -m benchmarks.flight205 --root runs/205 --stage runs/205/raw
python -m benchmarks.flight205_ordered --root runs/205 --write
python -m benchmarks.flight205_safety --root runs/205 --write
python -m benchmarks.flight205 --root runs/205
python -m benchmarks.flight205_ordered --root runs/205
python -m benchmarks.flight205_safety --root runs/205
python -m benchmarks.flight205_plot --root runs/205
```

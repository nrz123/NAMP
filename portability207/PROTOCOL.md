# R207 方法、统计口径与复现

[主要结果](README.md) · [续训](../experiments/flight207.py) · [闭环飞行](../experiments/flight207_run.py) · [同状态替换](../experiments/flight207_pairs.py) · [候选动作与复测](../experiments/flight207_menu.py) · [核验入口](../benchmarks/flight207.py)

## 保持不变的部分

复用 [Flight203](../scenarios/flight203.py) 和 [R197 配置](../experiments/flight197.py)。MuJoCo 3.3.7 六自由度刚体，12 维状态包含位置、姿态、线速度、角速度。控制持续 0.15 秒，分 6 步积分，每场至多 16 次控制。风扰按种子预置，仅在真实执行和事后回放加入。进入半径 0.45 米的目标球成功。水平半径达到 5 米、绝对高度达到 1 米、横滚俯仰向量长度达到 0.75 或偏航绝对值达到 1 时失败，失败优先。无中间奖励，超时为零。

沿目标方向顺向起飞的近、中、远、超远分别为 1.2、2.4、3.6、4.5 米，初速约 1.6 米/秒，带初始扰动。另有 3.6 米静止、横向和反向起飞。每个种子的七项任务共用风扰。任务间初始方向按场景设定变化。

完整 NAMP 保留 17 个代表动作、实际连续控制加权融合、真实动力学、区域价值继承、格中心锚点、吸收和自循环处理、同尺度近邻规律外推、稀疏 C 先验、PUCT、每轮重建与粗到细回传。深度 12，细格预算 8、上限 10，粗图外推名额 4，最多 3 次粗化，最大精度指数 3，搜索预算 5，3 次常规价值迭代，视根节点缺失情况最多再补 1 次，融合系数 0.5，跨尺度衰减 0.9。保留 R206 的正式原版。未启用 R206 的全停格恢复实验、R205 的保护、格内采样、粗层回补或 B 网络。没有添加接管规则。

每次规划最多 4,000 次动力学预测、1.5 秒进程 CPU，首次计入 57 次冷启动查询和规划器初始化。每次独立核查，余量不转移。存档加载、分支复制、写盘、统计与事后积分不计入控制成本。在线表只统计飞行器实际控制。重建、探测、替换后续决策、备选动作和额外风扰的规划逐次受同一上限约束，单独记录成本。实验用副本只在读取 PUCT 节点时复制其状态，父规划器在分支完成前保持不动。计时依赖硬件和进程负载。

## 学习流与闭环对照

两条训练流分别从 R206 的 [A](../portability206/a/) 和 [B](../portability206/b/) 继续，复制 C 权重、PUCT 统计和历史方向。训练种子 207001 至 207070，奇偶分流，每流每任务 5 回合，沿用原反馈采样、共同扰动复测和更新条件。核验存档摘要、每回合前后分支号、实际反馈位置、C 更新、树访问增量和真实轨迹。归档时只对 JSON 做无损重压缩。

测试用未参加训练的 207201 至 207264，每组 64 个种子、448 个起点。续训前后分别冻结同一流、同一时点的参数，按种子和任务轮换运行顺序，场次之间不写回。四组各自独立飞到终局。前缀 pre_ 表示续训前。

| 标识 | 干预方式 | 可以回答的问题 |
|---|---|---|
| full | 原版完整 NAMP | 原版能否完成任务 |
| zero | 保留粗层正区域锚点的吸收，将其区域回报置零。显式动力学终止事件和细层奖励保持原值 | 粗层正区域锚点信号的增量作用 |
| off | 继续生成全尺度图，拦截粗层新增的区域估计写入，保留细层写入和固定锚点 | 全部粗层新增区域价值的净影响，含正负信息 |
| fine | 最大尺度数设为 1 | 独立纯细层的实际效果和成本 |

zero 和 off 均沿用 [R200 的实验干预](../experiments/flight200_run.py)。干预会影响后续的选行、方向搜索及区域继承。两个差值有重叠，不能简单相减来估计单独的负价值贡献。纯细层仍使用完整细层推演、价值迭代和相同行为规则。

闭环的 hit、miss 由独立 fine 组首决策的任一迭代是否有正锚点到达概率确定。分组对所有对照固定。far 包括至少 3.6 米的五项任务。far_miss 取两者交集。续训前后纯细层逐步核验，忽略运行时间后应完全一致。

## 在同一状态上隔离当前动作

从续训后 full 的每个实际决策出发，先按相同真实状态、风扰时钟、已有区域价值、C 先验和 PUCT 历史复制规划器，再独立求一次纯细层决策。该探测保留完整历史中已经写入的价值，避免拿另一条轨迹的状态来比较。它只用于分组。由此得到以下互斥类别。

| 类别 | 条件 |
|---|---|
| hit | 独立同状态细层探测触达正锚点 |
| coarse | 探测与原版内部细层均未触达，原版至少一个粗层通过移动触达正锚点 |
| internal | 探测未触达，完整算法内部细层触达 |
| neither | 两种细层均未触达，未观察到粗层移动触达，可能含起点直接吸收 |

miss 合并后三类。exclusive 在 coarse 中进一步排除粗起点正吸收，以及任一方案已经查询到真实正后继或正格中心的情况。粗层移动触达只表示有正概率流到目标，与闭环成功分开统计。

每次都重算 off。在 full 的粗层存在正锚点到达概率时再重算 zero。对 coarse 和每场首次 hit 还额外比较纯细层探测动作。先核对重算 full 的动作、全部候选 Q、各轮 V、路径、锚点、调用数和终局。另核对第一步探测与独立对照的首决策。只在同一份 full 规划后的状态上替换本次指令，之后全部恢复 full 逐步重规划直至真实终止或超时。重复的相同动作共用后续轨迹。场地、未来风扰和起点均相同。该干预隔离当前指令的直接后果，完整闭环还包含历史价值和后续动作分叉。

### 方向、动作和成败各自如何判定

- 方向检验用当前位置到目标的单位向量，比较执行一次后速度在该方向上的投影。相同初速度和风扰在做差时抵消。正差表示更快朝向目标，不保证已经由远离转为接近。
- 四步进展用当前到目标的欧氏距离减去四步后距离。若更早成功或到达任务时间上限，使用末状态。任一方四步内越界则该对不参与四步方向比较，安全后果仍进入失败和回报统计。后续三步的重规划也是当前动作造成的后果之一。
- 动作和方向差异阈值为 1e-6，Q 与 V 为 1e-9。value_changed 比较完整的根价值序列，两者迭代轮数不同时记为序列有变化。成败直接用真实终局。动作回报为终局标签乘以 0.97 的剩余实际控制步数次方，成功为 +1、超时 0、失败 −1。提前成功更优，延迟失败的折扣损失较小。差异不超过 1e-10 记同分。胜率仅在有差异的样本中计算，另列同分和全部样本平均差。
- effects 表的 control 是被替换的动作来源，所有差值为 full 减对照。safety_delta 单独约定为避免失败数减新增失败数，再除以组内决策数。better、worse 用折扣终局，win、loss 只看是否成功。closer、farther 为四步进展的优劣次数，faster、slower 为首步目标方向速度的优劣次数。
- 一场可贡献多次决策。单次替换的成功次数不可当作独立飞行场次。比较不同阶段的效应时，应结合距离、剩余时间及阶段内候选的差异。

### 自然接管

按同状态纯细层探测依次划分从未触达且当前仍未触达 before、首次触达 first、连续触达 kept、曾经触达而当前未触达 lost、失去后重新触达 regained。只有从未触达到首次触达的相邻两步都存在时才进入配对交接表。比较两步分别屏蔽粗层新增价值后的动作变化、回报胜负和后续是否又失去目标。动作变化率下降表明即时影响减弱，不能单独证明引导有益，也不能证明发生永久接管。

## 17 个代表动作、实际连续命令和共同风扰

抽样不读取终局、动作结果和未来风扰。按 coarse、hit、neither 三组分别抽样。每个种子在组内全部符合条件的决策中均匀选一个，各训练流再随机选至多 16 个不同种子，随机种子 207。单组最多 32 个状态。internal 只进入全量同状态对照。三类等额抽取不能据此推算自然发生比例。

每个状态从相同 full 规划后副本出发，将 17 个代表动作以及 full、off、fine 和可用时的 zero 所提议的实际动作分别执行一次，之后使用完整 NAMP 重新规划。相同命令只运行一次，重复使用其结果。所有动作都用同一风扰序列，核对原动作能够逐步复现线上决策。

- actual_rate 以实际连续控制为准，比较其折扣终局回报是否达到全部已评估动作中的最高值。只在该状态至少有两个不同回报时计入分母 actual_n。并列最佳均算命中。avg_regret 是全部抽样状态上的最佳回报减去所选回报的均值。
- top17_rate 以每个方案的 17 个代表动作中 Q 最高的动作作为选择，只对照这 17 个动作的终局回报，全同分剔除。该指标与控制器最终执行的加权动作分开。
- 每个抽样状态另外产生三组与原风扰不同的未来风扰，各组只复测各规划方案的实际命令，保持首动作不变，之后继续完整重规划。真实轨迹前缀不变。复测不进入学习。重复风扰不增加独立种子数。
- 这些准确率以有限候选和指定后续策略为参照，不能解释为对所有连续动作的全局最优率。zero 只在完整策略出现粗层正锚点的样本中有记录。accuracy 中 delta 用相同样本上的 full 减该行方案，避免比较不同子集。

### 补充全量检查

在飞行进行中观察到粗层独立触达的频率较低，增设全量复测。沿用上面的 17 个动作、实际连续命令和三组额外共同风扰，覆盖全部 coarse 以及首步未触达、后来首次 hit 的状态。分层随机样本单独保留。两者重叠时复用已运行的轨迹，每张统计表中各计一次，不将这两张表相加。补充表每个状态等权，同一训练流内按飞行种子整簇重采样。extra 表中的 hit 仅指延迟首次触达，抽样表中的 hit 则包括任何细层可达时刻。

[starts.csv](starts.csv) 按任务起点计数。[distance.csv](distance.csv) 在完整策略实际经过的状态上按当前距离分组，边界 1.2、2.4、3.6 米归入右侧区间，包含下界。decisions 表示该组纯细探测未触达的决策数，contacts 为其中原版内部细层也没触达、粗层移动触达的次数，其余干预结果仅在 contacts 上比较 full 与 zero。full_toward、zero_toward 表示第一步之后朝目标的速度投影超过 1e-6，turned_toward 和 turned_away 记录两组在该阈值两侧的变化。full_advanced、zero_advanced 对应四步内安全样本中目标距离净减少超过 1e-6 米的次数。阶段和距离由原版所走轨迹决定，不作跨阶段因果推断。

- [补充准确率](extra_accuracy.csv) 和 [补充风扰复测](extra_retest.csv) 由[所有相关决策的原始动作结果](extra_actions.csv)和[额外风扰结果](extra_winds.csv)复算。[追加成本](extra_cost.csv)仅含未被原始抽样覆盖的状态，原始数据另存于两条流下的 extra.json.gz。
- [抽样一致性](consistency.csv)与[全量一致性](extra_consistency.csv)每行汇总同一状态上原风扰和三次新风扰的四个配对结果。wins、losses 比较是否成功，better、worse 比较折扣终局，avg_return_delta 为四次平均回报差。重复测量不视为四个新起点。

### 停滞保护的附加检查

发现个别实际指令改变而 17 个代表动作评分不变后，追加[执行顺序跟踪](selection.csv)。覆盖所有 coarse，以及其他组中正值置零对照存在上述差异的状态。核对两种方案的根节点评分、连续指令融合、停滞保护前后及最终执行选择。调用原函数，保留原返回值。停滞时是否有锚点记录会影响原有的脱困选行逻辑。正值置零可能同时改变这条路径，因而并非隔离数值回传的纯干预。

在全部 coarse 的完整方案中，停滞保护与最终复核均未改选。对置零方案中保护改选的状态，从该方案取得保护介入前的实际融合指令，放到同一份完整规划后的状态上执行，之后使用原版完整策略重规划。其余状态复用原已执行过的同一指令。[对照结果](blend.csv)、[补充规划成本](blend_cost.csv)和[轨迹](blend.json.gz)单独存档。它检验去除本次脱困改选后结论是否依赖该环节，无法隔离更早的方向选择或备份路径。附加动作不进入原定的候选最佳率分母。

## 区间与数据

按训练流分层，在奇数和偶数种子中各有放回抽取 32 个种子。一个种子的任务、决策、方法、风扰重复整体抽取，随机种子 207，共 10,000 次。配对差和比例取 2.5% 与 97.5% 分位。分母为零的重采样不计，原分母为零时留空。每项任务起点等权，阶段内每次决策等权。测量时间因机器负载而变。区间未做多重比较校正，小样本、子集、后验阶段和接管分析均需独立重复。区间反映起点差异，两条学习流不能估计所有训练初始化的不确定性。

- [summary.csv](summary.csv) 与 [paired.csv](paired.csv) 记录闭环与配对效果。avg_ms 和 avg_calls 按全部在线决策计算，ms 和 per_calls 先按场求均值。[逐场记录一](flights_1.csv)和[二](flights_2.csv)按种子拆分。
- [timing.csv](timing.csv) 记录每一步独立探测的触达阶段。[effects.csv](effects.csv) 汇总同状态单动作替换。[handover.csv](handover.csv) 和 [switch.csv](switch.csv) 记录配对交接。comparisons_1.csv 至 comparisons_8.csv 按种子顺序每 8 个拆分。
- [actions.csv](actions.csv) 和 [accuracy.csv](accuracy.csv) 记录候选回放。[winds.csv](winds.csv) 与 [retest.csv](retest.csv) 记录新风扰。
- [training.csv](training.csv) 和 [feedback.csv](feedback.csv) 记录训练。[audit_cost.csv](audit_cost.csv) 汇总离线决策。[trials](trials/) 按种子保存八组轨迹、同状态探测、单动作替换和真实终局，a、b 文件夹保留训练后快照、训练日志及有限候选复测原始数据。

## 复现步骤

使用 Linux、Python 3.12，在项目根目录执行。保留断言。绘图使用 Noto Sans CJK JP。

```bash
python -m pip install -r requirements-replay.txt mujoco==3.3.7 matplotlib==3.10.8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
python -m unittest discover -s tests -v
python -m benchmarks.flight207
python -m benchmarks.flight207_distance
python -m benchmarks.flight207_extra
python -m benchmarks.flight207_selection
python -m benchmarks.flight207_blend
python -m benchmarks.flight207_plot
```

完整重跑另选空目录。可降低 workers 数目以减少内存占用。程序会跳过已写出的分片，请勿混用其他版本的原始记录。重跑时间读数不要求与归档一致。核验归档时，先重新积分执行动作，再复算统计表并逐字节比对。

```bash
python -m experiments.flight207 runs/207
python -m experiments.flight207_run runs/207/raw --root runs/207 --arms pre_full pre_off pre_zero pre_fine --workers 5
python -m experiments.flight207_menu runs/207/raw --root runs/207 --workers 8
python -m experiments.flight207_extra runs/207/raw --root runs/207 --workers 8
python -m benchmarks.flight207 --root runs/207 --stage runs/207/raw
python -m benchmarks.flight207 --root runs/207
python -m benchmarks.flight207_distance --root runs/207 --write
python -m benchmarks.flight207_distance --root runs/207
python -m benchmarks.flight207_extra --root runs/207 --stage runs/207/raw
python -m benchmarks.flight207_extra --root runs/207
python -m benchmarks.flight207_selection --root runs/207 --write
python -m benchmarks.flight207_blend --root runs/207 --run
python -m benchmarks.flight207_blend --root runs/207
python -m benchmarks.flight207_plot --root runs/207
```

## 独立检查测试起点的物理可达性

额外沿用 [R203 可达性检查器](../experiments/flight203_feasible.py)，仅查看在相同 16 步时限、风扰与动作边界内，是否存在可实现成功的轨迹。读取当前真实状态和目标，用场景专用反馈生成控制，也可按累计误差投影到同一套 17 个代表动作。该离线检查不提供奖励、动作、先验或训练样本给 NAMP，不纳入四组配对统计或在线成本。输出依次为任务、连续控制可达数、离散控制可达数。

```bash
python - <<'PY'
from experiments.flight203_feasible import TASKS, witness
from experiments.flight207 import TEST
for t in TASKS:
    print(t, *(sum(witness(c, t, d)["event"] == 1 for c in TEST) for d in (False, True)))
PY
```

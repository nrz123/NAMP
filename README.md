# NAMP 1.8.0 · 神经网络引导的多尺度马尔可夫链规划

[从一次决策读懂 NAMP](READING.md) 用双罐案例 435100 解释建链、锚点、精度扩张、价值回传与真实轨迹反馈。建议在项目根目录用 Python 3.12 运行。演示从已有 C 和 PUCT 快照起步，只在临时目录写入。

```bash
python -m pip install -r requirements-replay.txt
python -m scenarios.walkthrough
```

- [namp](namp/) 提供通用算法。公共接口包括 `Environment`、`Config`、`RiskConfig`、`CrossConfig` 和 `run_episode`。单独安装 `pip install .` 只安装这一层。
- [scenarios](scenarios/) 定义储罐动力学、锚点、任务评分、成功条件与存档位置。
- [experiments](experiments/) 组织多条训练流和对照实验。[benchmarks](benchmarks/) 核对历史结果。[tests](tests/) 包含独立于储罐的一维任务。

## 从哪段代码开始看

[Planner.plan](namp/planner.py) 串起一次决策。先在 `_build_levels` 看细链和逐级粗化，再到 [coarse_to_fine](namp/regression.py) 看价值如何回到根节点。`_schedule_pass` 决定是否补充推演，`_choose_action` 选出动作。只有 `execute` 会推进真实环境。

| 想看哪条规则 | 入口 |
|---|---|
| 各尺度以当前状态为原点，区域按物理坐标保存 | [RegionPlanner.plan](namp/regional.py)、[RegionView](namp/regions.py) |
| 自循环点的价值如何传给前驱 | [Model.stopped_boundary](namp/graph.py)、[edge_moments](namp/uncertainty.py) |
| 继承价值如何引发补充推演 | [schedule](namp/candidate.py) |
| 加权行为如何与代表行为竞争 | [final_control](namp/weighted.py) |

复现 R211 至 R214 时，先读对应轮次的配置，如 [flight214.py](experiments/flight214.py)。四轮共用[续训和断点恢复](experiments/flight_training.py)、[冻结评测](experiments/flight_evaluation.py)与[存档核验](benchmarks/flight_archive.py)。各轮的命令、训练流和输出目录保持独立。

## 当前飞行算法　分组马尔可夫转移

[完整入口](experiments/flight_markov.py) 从未取整的具体状态开始推演。每个控制周期按三个条件规律生成后继。以位置 $X$、世界系线速度 $V$、旋转向量和机体系角速度 $R$ 表示状态。一个行为 $a=(u,b,c,d)$ 同时决定推力指令 $u$ 和三个旋转指令 $h=(b,c,d)$。

```mermaid
flowchart TD
    R["旋转状态 R 与旋转指令 h"] --> Z["姿态路径 Z 和旋转后继 R′"]
    Z --> W["速度路径 W 和速度后继 V′"]
    U["初速度 V 与推力指令 u"] --> W
    W --> Y["位置后继 X′"]
    X["初始位置 X"] --> Y
    Z --> T["同一行为的后继 (X′, V′, R′)"]
    W --> T
    Y --> T
    T --> P["按统一行为概率累加质量"]
```

| 条件规律 | 计算结果 | 单次决策内的复用条件 |
|---|---|---|
| $K_R(R',Z\mid R,h)$ | 下一旋转状态、六个子步开始时的机体推力轴 $Z$ | $R,h$ 相同，允许位置、线速度、推力改变 |
| $K_V(W\mid V,Z,u)$ | 六个子步末的线速度序列 $W$，最后一项为 $V'$ | 同一旋转路径和推力先共享增量，再按初速度分别积分 |
| $K_X(X'\mid X,W)$ | 依次累加六段位移得到位置 | 初速度和运动增量相同，允许换起点复用位移序列 |

[场景实现](scenarios/flight_markov.py) 仅适用于当前质心施力、单位质量、无接触、无空气阻力的自由飞行器。每个新的 $(R,h)$ 仍通过一次计入预算的 MuJoCo 样本取得旋转轨迹。17 个代表行为中，零控制和两个纯推力行为共享同一条旋转轨迹，首次只需查询 15 种旋转指令。查询时固定 $X=0$，取第一条请求的初速度和推力，同时保留该条件下 MuJoCo 的速度及位移序列。其他推力或初速度只复用相同旋转条件下的姿态路径，再计算自己的速度和位移。令 $W_0=V$、$X_0=X$、$g=(0,0,-9.81)$、$\Delta t=0.025$ 秒。对 $j=1,\ldots,6$ 依次计算

$$
W_j=W_{j-1}+\Delta t\left[(9.81+4u) Z_{j-1}+g\right],\qquad
X_j=X_{j-1}+\Delta t W_j.
$$

每条路径使用子步起始姿态和子步末速度。仅凭末姿态与末速度无法还原整段位移。接近细层位置或速度格面、位置锚点边界或疑似原地不动时，按完整初态和行为直接复算并计费。每次真实执行仍由原场景施加风扰，计划阶段不读取未来扰动。

[分组转移核](namp/markov.py) 在当前确定性场景中对每个给定行为生成一条分支。设 $\pi(a\mid s)$ 为本轮统一的行为 Softmax，$F_G(s,a)$ 为上表生成的组后继，则前向转移为

$$
P_\pi(x',v',r'\mid s)=\sum_a \pi(a\mid s)
\prod_{G\in\{X,V,R\}}\mathbf{1}\{s'_G=F_G(s,a)\}.
$$

三组在同一个行为分支内绑定，之后才累加概率。若两个行为分别产生 $(x_1,v_1,r_1)$ 和 $(x_2,v_2,r_2)$，它们各自只得到该行为的质量，不额外生成 $(x_1,v_2,r_1)$。相同后继的概率相加。固定根行为时使用单点分布。吸收事件单独记账，普通分支交给[稀疏条件图](namp/conditional.py)传播。后继仍登记完整的 12 维坐标，用于终止判定、精确节点匹配、粗层投影及价值回传。分组共享只减少重复的动力学计算，无法保证减少联合节点数或 CPU 时间。

```python
from experiments.flight_markov import make

p = make(222201, "near")
p.boundary.env.begin()
d = p.plan()
print(d.action, d.verification["q_vectors"])
for key in ("rotation_rows", "driver_rows", "velocity_rows", "position_rows",
            "rotation_hits", "velocity_path_hits", "group_rechecks", "oracle_samples"):
    print(key, p.metrics[key])
```

示例只演示接口。`rotation_rows` 是新旋转查询数，`driver_rows` 只统计额外按姿态路径解析计算的速度增量序列。`velocity_rows` 包括随初次查询取得的速度轨迹，`position_rows` 统计全部请求的后继。`oracle_samples` 包含旋转查询和边界复算，另计首次校准的 57 个样本。

### 核对方法与结果

第一条命令运行分组测试。第二条使用独立的联合动力学作对照，给 64 个随机初态各配 17 个控制，依次改变位置、初速度和推力，并打乱控制顺序。4,352 个后继的最大坐标绝对误差小于 $8.89\times10^{-16}$，细格地址与终止判定均无差异。这里特意构造了可共享旋转的条件，1,088 个分组动力学样本仅代表这组数据。

第三条命令从 `../r222/training/exact/{a,b}` 按训练流加载 C 和 PUCT 存档，在 7 种起始条件、2 个种子上与上版具体状态模型交替顺序配对。每侧使用独立树视图、相同的 4000 个动力学样本和 1.5 秒进程 CPU 上限，包含初始校准。保留预算中断，只有双方都完成时比较行为、各轮各尺度节点数和同一控制的双通道 Q。输出每行一对 JSON 记录。

```bash
python -m unittest discover -s tests -p test_flight_markov.py -v
python -m benchmarks.flight_markov
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python -m benchmarks.flight_markov ../r222
```

[本次首步记录](benchmarks/flight_markov_pairs.jsonl) 的耗时与中断数受机器负载影响。新模型在 222201 的 forward、farther 及 222202 的 cross 超时。其余 11 对的候选控制、最终选择、各轮各尺度节点数一致，双通道 Q 的最大绝对差小于 $5.56\times10^{-17}$。

| 指标 | 上版具体状态模型 | 分组转移模型 |
|---|---:|---:|
| 预算内完成的首步 | 14 / 14 | 11 / 14 |
| 共同完成的 11 对中进入粗层 | 7 | 7 |
| 共同完成的联合后继行数 | 20,428 | 20,428 |
| 共同完成的动力学样本总数 | 17,969 | 13,979 |
| 共同完成的进程 CPU 时间 | 6.578 秒 | 8.137 秒 |

分组模型减少了 22.2% 的物理采样，但本次 CPU 时间增加了 23.7%。它仍计算全部联合后继，还要维护条件表、做分组积分并复算敏感边界。首步检查不推进真实环境，不更新存档，也不能用于估算闭环成功率。

## 具体状态推演与分组双通道价值

分组转移沿用下述节点和价值规则。上版对照入口为 [experiments/flight_state.py](experiments/flight_state.py)。底层按完整物理状态展开，区域表按位置、线速度、姿态与角速度三组保存价值。每个值按 **负值、正值** 的顺序记录。完整状态仍然决定行为、后继及终止事件。

```python
from experiments.flight_state import make

p = make(222201, "reverse")  # 默认 exact，冻结评估
p.boundary.env.begin()
d = p.plan()
print(d.passes[0]["before_vector"], d.passes[-1]["after_vector"])
for (action, score), pair in zip(d.candidates, d.verification["q_vectors"], strict=True):
    print(action, pair, score)
```

- **传播**　[底层节点](namp/state_nodes.py) 代表真实观测或仿真生成的连续状态。若两个不同后继位于同一细格，可各自占用节点预算并继续推演。相同状态的同期到达概率相加。真实终止优先，只有非终止后继与源状态数值相同才是底层自循环。根动作补算、融合动作复评也查询具体状态。
- **粗化**　C 与 PUCT 仍读格长坐标。每格只取最早一层的到达总质量。构造抽象行为时，同一子格的各个已达状态分别按纯 Q 计算行为 Softmax，再按它们各自的首达质量归一加权。没有已达状态的几何子格仍取裁剪后的中心作为一次明确的动力学起点。粗层继续投影端点和删除自循环。
- **分组**　默认 `exact` 保留条件概率图。可选 `split` 使用普通稀疏传播，`limited` 额外限制同层相同位置和速度下新增的旋转分支。三者均启用具体状态和[分组区域表](namp/group_values.py)。连续坐标完全相同的机会少，限分支不一定节省计算。

令 $G$ 依次为位置、线速度、旋转状态，$B_G(s)$ 为状态所在的分组物理区域。三张表各保存一对数。当前读取和评分默认等权。

$$
\mathbf U(s)=\frac{1}{3}\sum_G \mathbf U_G(B_G(s)),\qquad
\mathbf Q(s,a)=(-c(s,a),0)+\sum_{y,\tau}P(y,\tau\mid s,a)\gamma^\tau\mathbf U(y).
$$

正锚点取 $(0,1)$，负锚点取 $(-1,0)$。固定边界在完整状态上判断，不写进共享的分组区域。缺记录的组使用该状态的 $(v_-e^{-d_-/L_-},v_+e^{-d_+/L_+})$，底层距离取具体状态，粗层取区域中心。只命中部分组时仍然标记为缺值。全部组均有正式记录且均为本地覆盖才结束本地补算。

行为评分用 $Q^-+Q^+$。利用求和的线性性，矩阵算子可直接处理两分量的和。前向探索、回传风险扣分和执行缺值扣分保持原规则。执行分为 $Q^-+Q^+-0.45\sigma-0.97M$。同一行为的两个分量一起回传，无须把风险和缺值扣分重复写入价值。负通道含行为成本，两项均为折扣价值，不是概率。

每轮从粗到细、每个尺度从后向前处理。每一深度先冻结读取，确定各状态的同一个最优行为 $a_s^*$。将本层选中结果按到达质量 $m_s$ 汇总后，向每个组区域各写一次。

$$
\mathbf I_{G,B}=\frac{\sum_{s:B_G(s)=B}m_s\mathbf Q(s,a_s^*)}
{\sum_{s:B_G(s)=B}m_s},\qquad
\mathbf U'_{G,B}=p\widetilde{\mathbf U}_{G,B}+(1-p)\mathbf I_{G,B}.
$$

仅有正质量的普通状态参与。初次写入 $p=0$，后续 $p=0.5$。每组分别取最新有效覆盖。由更粗区域 $C$ 继承时，两分量同乘 $(|C\cap B|/|C|)^{1/d_G}$，其中 $d_G$ 为本组维数。移动局部原点时保留世界坐标区域。分组共享会使原本不同的联合状态读到相同的分组估计，等权读值是一种近似。

已有 R222 存档时运行 `python -m benchmarks.flight_state ../r222` 可校验两条冻结训练流的 14 个首步，包括概率守恒、向量投影和最终行为评分。每个首步限 4000 个动力学样本及 1.5 秒进程 CPU。单独调用上面的 `make` 不加载快照，直接 `plan` 也不施加外部 CPU 计时器。较早的距离初值版本仍可通过下节入口复现。

## 旧版飞行入口与通用区域初始化

[距离初值版入口](experiments/flight_anchor.py) 沿用完整联合状态、区域回传和统一行为 Softmax，默认使用 split，也支持 exact 与 limited。历史 R222 及以前的飞行入口继续按零值复现。通用 `RegionPlanner` 和 `RegionField` 默认开启 [AnchorDecay](namp/anchor_decay.py)。

设 $x$ 为当前尺度格子在物理空间的中心。分别找距离最近的正、负锚点区域，取它们的带符号固定值 $v_+>0$、$v_-<0$ 和距离 $d_+,d_-$。未赋值时读取

$$
V_0(x) = v_+ \exp(-d_+/L_+) + v_- \exp(-d_-/L_-).
$$

两类分别按最近距离选择。某类无可用几何信息时该项为零。例如 $v_+=1$、$v_-=-1$、$d_+=0.5$、$d_-=2$、$L_+=L_-=1$ 时，初值约为 $0.4712$。衰减长度越大，远处的影响越强。两项默认长度均为 1，尚未针对任务调参。

- 显式 `AnchorRegion` 取中心到盒子的最短欧氏距离，周期维考虑跨缝距离。特殊区域可在环境中实现 `anchor_distances(feature)`，返回若干组 `(非负距离, 带符号锚点值)`。只有命中判定且没有几何信息的场景仍按原缺省值读取。
- [飞行器](scenarios/flight197.py) 的正距离取到目标球的最短距离。负距离取水平活动范围、高度、倾斜和偏航四项剩余裕度的最小值。按当前特征坐标，位置 1 米和角度 1 弧度各计 1 个距离单位。速度不改变这些固定锚点。平移复用的动力学仍按目标实际位置查询初值。
- 固定锚点和已停止格点保持原有规则。局部或继承的区域记录优先于初值，包括显式零值。初值仅进入价值读取和后继评分，不作为奖励累加，不触发吸收，不登记触达。首次正式写入不和初值融合，后续按原公式融合。
- `view.get(point, 0.0)`、批量读取和风险估计使用相同初值。`lookup`、`covered`、`provenance` 和 `field.read` 仍只反映真实记录或固定锚点。移动坐标原点时会清除旧的初值缓存。

```python
from experiments.flight_anchor import make
from namp import AnchorDecay

planner = make(222201, "cross", anchor_decay=AnchorDecay(positive=1.0, negative=1.0))
planner.boundary.env.begin()
decision = planner.plan()
print(decision.passes[0]["before"])
```

传入 `anchor_decay=None` 可恢复零初值。若已有 R222 数据包，可在仓库根目录运行 `python -m benchmarks.flight_anchor ../r222 --arm split` 对照两条冻结训练流。每种任务只做首次决策，输出种子、任务、组别、首轮根初值、17 个代表行为概率最大绝对差、最终动作是否改变。预算中断单列。此检查不执行控制、不更新学习参数。

## 当前规则　全自循环格点的负价值回传

区域规划器保留进入全自循环格点的概率。普通格点的所有行为都完全自循环时，取固定价值 −1、方差 0。只能到达此类格点的前驱继续正常回传，在单步确定转移且无其他收益或成本时得到 −γ。单个完全自循环行为仍排除在选择和加权平均之外。详见[价值定义和算例](REGIONS.md#全自循环格点的负价值回传)。

## R222　分组马尔可夫概率推演

[条件概率图、对照结果与复核](portability222/README.md) 对比原联合图、完整条件关联和按位置及线速度限制姿态分支。限制分支使 112 场中进入粗层的场次从 42 增到 97，成功从 24 变为 22，总 CPU 增加 37.37%。保留原默认设置。

## R221　动力学维度分离

[飞行器实验与复核](portability221/README.md) 在保留联合状态和完整价值回传的条件下复用位置与线速度变化。相对仅位置复用，112 场总调用减少 2.18%，两组均成功 27 场。只在共同进入粗层的 118 个决策上比较，调用减少 12.41%。

## R220　预设平移不变维度

[飞行入口](experiments/flight220.py) 默认从第一次粗化起复用位置平移规律。每个位置重新判断边界和锚点，按当地价值重新计算行为概率。[配置、实验和复现](portability220/README.md) 给出按需复用与全程复用的配对检查。

## R219.1　递归构造抽象行为并剔除粗格自循环

[飞行入口](experiments/flight219.py) 对每个待求粗格枚举全部合法直接子格。每个子格各自产生一条按行为价值 Softmax 加权的候选分布。先剔除全自循环行为，部分自循环分支只记为停止，其余概率不放大。外推点同样逐层递归到动力学。[规则与验证](portability219/README.md) 记录三次固定方向粗化和四场冻结闭环检查。

## R218　行为筛选与扩散控制

[实验结果与复现](portability218/README.md) 记录 140 个续训窗口和 560 场配对飞行。格点上限统一为 20。分差筛选叠加 Top-3 后首层扩散减慢，粗层正锚点触达增加，但 CPU 中断增多。只剪低概率后继和全行为 Softmax 均成功 29/112 场，前者 CPU 中断从 15 场降至 3 场。[筛选规则](namp/filtered.py) 仅由实验组启用。

## R217　固定温度 Softmax 的格点上限

[闭环结果与复现](portability217/README.md) · [逐场结果](portability217/flights.csv) · [配对差值](portability217/paired.csv) · [续训记录](portability217/training.csv)

六档各 112 场。10 格提高到 40 格后，进入粗层的场次由 10 增至 46，粗层触达正锚点由 9 增至 17。40 格有 45 场因 CPU 超限中断，按所有场次统计的成功数由 34 降至 28。保留现有默认参数。

## R216　多行为 Softmax 概率加权扩散

[实验结果与复现](portability216/README.md) · [主评测](portability216/summary.csv) · [逐轮概率](portability216/concentration.csv) · [首行为干预](portability216/probe_summary.csv)

每组 224 个配对场景，按最高分、固定温度、递减温度、Top-3 排列，同上限补跑后成功 58、62、62、55 场，高度越界 41、3、5、43 场。全行为扩散首轮平均只展开 2.07 层，整场正锚点触达从 163 场降至 89 场。56 对首行为干预中，没有观察到第三轮首选比第一轮更可靠。多行为扩散仅通过实验配置启用，保留原默认策略。

## R215　全自循环格点负价值回传对照

[配对结果、来源追踪与复现](portability215/README.md) · [逐场续训后评测](portability215/continued/flights.csv)

共用 R214 存档和分别续训后各测同样的 224 对飞行。首步有 127 对的合格动作收到不同程度的自循环扣分，64 对改选。独立续训后，成功由 65 场变为 61 场，高度越界由 53 场变为 48 场，任务超时由 70 场增至 87 场。两条训练流的成功数一升一降，尚未观察到稳定改善。

## R214　完全自循环过滤与加权动作重新择优

[闭环评测与配对分析](portability214/README.md) · [复现说明](portability214/PROTOCOL.md) · [动作选择公式](REGIONS.md#完全自循环与最终动作)

R214 实验排除完全自循环行为，当时普通全自循环格点取零。加权动作需要用自身转移重算得分，严格胜过合格代表行为才执行。使用 `replay_r214=True` 重放当时的零值规则，使用 `replay_r213=True` 重放更早的行为选择规则。

两组从相同的 R213 存档分别续训。224 对飞行中，首次限时成功均为 64 场。同预算补齐后，高度越界由 48 场降至 41 场，成功由 64 场增至 65 场。两条训练流的变化方向相反。双方首次均完整结束的 200 对中，高度越界为 39 对 38，成功均为 63。当前数据尚未证实稳定收益。

## R213　每次决策以真实状态为原点

[闭环结果与高度诊断](portability213/README.md) · [复现说明](portability213/PROTOCOL.md) · [坐标和存储规则](REGIONS.md#每次决策的真实原点与全局存储)

区域规划器默认按当前真实状态重设所有尺度原点，以全局物理区域保留历史价值，同时限制粗化跨度。224 对飞行中，移动组 32,983 次根格检查全部通过。补齐同上限重跑后成功数由 69 变为 63，高度越界由 7 增至 55。仅粗层触达时，执行动作收到本次粗层正贡献且得正分的比例由 56.76% 变为 56.73%。固定网格可显式设置 `center_on_state=False`。

## 当前算法更新　继承价值与本层推演

[RegionPlanner](namp/regional.py) 默认按区域相交识别正锚点。有界维度合并为单格后，C 与 PUCT 不再扩张该维。粗到细价值回传使用有效交集占有效粗区域体积比例的 $d$ 次方根，飞行器取 $d=12$。继承值参与评分，只有本层推演过的普通后继才视为已覆盖。规划器删除了连续停滞后的动作改选。固定锚点和真实越界继续吸收，马尔可夫转移概率保持原定义。见[区域定义及算例](REGIONS.md)。

## 按各维推演跨度限制粗化

[区域规划器](REGIONS.md#按本轮推演跨度限制下一层格长) 默认要求每个拟粗化维度的本层最远首达位移严格超过新格长。逐轮计算后再交给 C 和 PUCT 选方向。跨度不足的维度保持不变。

[回放 R212 的 310 次仅粗层触达决策](span213/README.md) 时，仅靠粗层根区域命中的次数由 108 降至 13。不过，改后 196 次所有尺度均未触达目标。带本次粗层正贡献且最终得正分的拟执行动作由 71 个变为 67 个。回放固定原有飞行历史和学习存档，无法据此推断闭环成功率。

## R212　正负锚点独立传播与跨尺度冲突

[结果与失效分析](portability212/README.md) · [算法和复现步骤](portability212/PROTOCOL.md) · [配对区间](portability212/paired.csv)

五组分别从 R211 优先 3 轮存档续训 28 回合。分开传播并保留净值评分时，224 对完整轨迹完全相同。本层优先消除了记录到的粗层负值翻转，高度越界仍有 84 场。证据降权的首测成功数由 57 增至 63，补齐同上限复测后高度越界由 83 降至 73，两项差异的配对区间均跨过零。原始组仅粗层触达的 310 次决策中，有 108 次只有粗层根区域相交，没有向根动作传入本次粗层正贡献。保留默认策略。

## R211　优先推演最终候选与计算资源分配

[实验报告](portability211/README.md) · [方法与复现](portability211/PROTOCOL.md) · [配对统计](portability211/paired.csv) · [执行动作与计算截止](portability211/outcomes.csv) · [训练核对](portability211/training.csv)

五组从同一对 R210 存档各续训 28 回合。三轮基础推演后，实验组优先推演仅有继承值的拟执行动作和参与加权的高分候选。每组评测相同的 224 个场景。若首次 CPU 截止记失败，原顺序成功 61 场，优先 1、3、6、12 轮分别成功 50、62、57、61 场。优先 3 轮相对原顺序的成功率差为 +0.45 个百分点，配对 95% 区间为 −4.91 至 +5.80。补齐同上限复测后，优先 12 轮成功 62 场，高度越界 95 场，原顺序高度越界 63 场。R211 调度器只在实验组开启，默认顺序不变。

## R210　几何平均折扣与补充推演

[实验报告](portability210/README.md) · [方法与复现](portability210/PROTOCOL.md) · [配对统计](portability210/paired.csv) · [训练核对](portability210/training.csv)

两组分别从同一对 R209 存档续训 28 回合。续训后 224 对闭环中，R209 成功 71 场，R210 成功 67 场，成功率差为 −1.79 个百分点，配对 95% 区间为 −9.82 至 +5.80。选中本层已推演后继的比例从 33.3% 提高到 46.8%，高度越界从 44 场增至 56 场。平均每步动力学调用增加 6.5%，CPU 时间增加 7.4%。本轮未观察到稳定的成功率收益。

## R209　有界维度单格停止与有效区域折扣

[实验报告](portability209/README.md) · [方法与复现](portability209/PROTOCOL.md) · [配对统计](portability209/paired.csv) · [训练存档核对](portability209/training.csv)

两组从 R208 各自续训 28 回合。224 对闭环评测中，对照成功 53 场，新版 55 场，成功率差为 +0.89 个百分点，配对 95% 区间为 −3.57 至 +4.91。超过单格所需指数的决策从 1,038 次降到 0 次。仅粗层命中的决策占比从 4.89% 提高到 10.90%，越界失败从 53 场增加到 73 场，尚未显示稳定的成功率收益。

## R208　正锚点停止规则与独立复验

[实验报告](portability208/README.md) · [方法与复现](portability208/PROTOCOL.md) · [配对差](portability208/paired.csv) · [接管检查](portability208/prefix_summary.csv)

沿用 R207 的两条训练流和飞行器动力学。达到两个不同正锚点坐标就停止本轮继续粗化，在筛选组比原版多成功 17/448 场。固定规则后的 896 个新起点上，原版、两坐标即停和纯细层分别成功 323、321 和 341 场。两坐标相对原版平均每步节省 4.67% CPU，成功率差为 −0.22 个百分点，配对 95% 区间为 −1.67 至 +1.34。核心算法保持不变。

反向起飞的 128 场中，原版前八步均未记录正目标信号。若先由原版执行 2、4、6 步，再交给同一场景专用反馈，在剩余时限内分别能完成 128、45、2 场。这项事后检查没有参与训练或规划。

## R207 远距离价值引导与细层接管

[实验报告](portability207/README.md) · [方法与复现](portability207/PROTOCOL.md) · [闭环配对](portability207/paired.csv) · [候选动作](portability207/extra_accuracy.csv) · [接管前后](portability207/switch.csv)

沿用 R206 的两条 C 与 PUCT 学习流续训 70 回合，完成 3,584 场闭环仿真。续训后 4,304 次细层探测未触达中，只有粗层经移动触达正锚点的有 73 次。在这些状态保留粗层正值，相比正值置零，单动作替换后多成功 8 次、少成功 2 次。首步细层未触达的 310 场独立闭环中，完整、正值置零、屏蔽粗层写入和纯细层分别成功 40、35、49、48 场，未显示完整策略有稳定的成功率优势。

77 场延迟首次触达的飞行中，粗层新增写入改变指令的比例从触达前一步的 74.0% 降至 51.9%。当步具有不同候选回报的 72 个状态中，完整与纯细层的实际指令命中最佳分别为 12 次和 19 次。保持核心算法和飞行器场景不变。

## R206 单次跨格规律、递归外推和真实空间跨度

[实验报告](portability206/README.md) · [设计与复现](portability206/PROTOCOL.md) · [配对区间](portability206/paired.csv) · [预测准确度](portability206/accuracy.csv)

固定格长翻倍后，71 个两端均未被吸收的单规律样本都能发出第二跳。给落点补入真实自循环后，49 个符合条件的样本都在原版停住，近邻恢复后全部能继续，43 个连续命中前两跳完整状态。

沿用 R205 两条学习流续训 70 回合，完成 4,032 场闭环飞行。原版上限从 4 增至 12，目标轴连续命中内的实际推进均约为 1.168 米。恢复上限 12 成功 151/448，同档原版 147/448，纯细层 157/448。恢复与同档原版的成功率差为 +0.89 个百分点，95% 配对区间为 −0.45 到 +2.46 个百分点。实验对照保留在独立入口，核心与场景未变。

## R205 粗尺度连续负吸收与预测跨度

[实验报告与复现](portability205/README.md) 完成 70 回合续训、4,032 条飞行和 7,391 次诊断规划。新样本中，82 条在 C 格判失败的路径有 76 条按原细层动作和风扰安全复现 A→A→C。相比仅保护起点，允许有下层证据的后继格继续推演，使平均匹配前缀由 3.75 延至 4.77 步，成功从 143 变为 139 次，越界从 75 增至 116 次。原版成功 162/448，保留中心判定和核心实现。

## R204 粗尺度运动规律放大与推演阻断

[实验报告与复现](portability204/README.md) 核对 4,480 条飞行和 6,720 次独立诊断规划。固定全维翻倍时，127 条 A→A→C 路径中，保护起点并屏蔽纯停止候选可使 126 条一步指向 C，但 70 条在 C 判失败。按原风扰重放，其中 68 条安全进入 C。自主选方向时完整原版相对仅细层的首出格匹配前缀延长 7.08%，成功 168 对 156 次。双干预仅成功 147 次，保留核心实现。

## R203 细层可达性边界与粗层的独立价值

[实验报告与复现](portability203/README.md) 在原近中远三档上增加静止、横向、反向起步和 4.5 米目标，共测试 448 个配对任务。续训后有 85 个决策在同状态纯细层未触达时由粗层独立触达，屏蔽粗层正价值改变了 64 次指令。完整多尺度、首次命中即停、纯细层分别成功 153、163、180 次。个别状态出现有效远端引导，整体成功率和资源消耗尚无优势。核心实现保持不变。

## R202 跨轮累计正锚点与停止时机

[实验报告与复现](portability202/README.md) 比较首次命中、连续两轮和跨轮累计两个或三个不同细层坐标。360 回合续训、2,304 条飞行和 1,671 个同状态决策表明，首次命中组相对原版的单次 CPU 在共用存档和各自续训后分别下降 13.9% 和 19.2%。成功率差的区间均跨过零。纯细层成功 149/192 次，仍需验证多尺度能否在更依赖远距离引导的任务中取得优势。

## R201 正锚点数量与粗化停止

[实验报告与复现](portability201/README.md) 完成 288 回合续训、1,728 条飞行和 1,660 个同状态决策对照。共用 R200 存档时，首个正锚点触发停止将平均粗化次数从 3.00 降至 1.50，单次决策 CPU 节省 18.5%，成功从 149/192 降到 139/192。所有测试中单轮细链最多命中一个不同正锚点坐标。阈值 2 和 3 都需先建粗层。停止条件仅在 R201 实验分支启用。

## R200 多尺度功能分工与自然接管

[实验报告与复现](portability200/README.md) 完成 72 回合续训、768 条配对飞行与 3,378 个同状态决策复核。途中细层首次触达正锚点时，屏蔽粗层新增价值会改变指令的次数从 46/55 降到 26/55，31 条飞行随后又失去细层命中。完整策略与全程屏蔽组成功 146/192 和 147/192。保留原格点中心判定和两条独立续训存档。

## R199 粗尺度锚点判定与状态信息保留

[实验报告与复现](portability199/README.md) 完成 216 回合独立续训和 1,728 条配对飞行。冻结同一组参数时，远档最粗层首轮带风有效前缀由 0.45 增至 2.25 步，首次规划的粗层非根终点命中从 26/64 降至 5/64。区域完全覆盖和下层分布均未提高实际成功率。保留原核心和各组独立存档。

## R198 粗尺度运动规律保真度与 C 网络有效学习

[实验报告与复现](portability198/README.md) 在原三档定点飞行任务中完成 216 个续训回合和 2,304 条测试轨迹。最粗层的十二维格点平均 1.07 个实际控制步即离格。无风一步复现率在直接投影边为 95.45%，近邻外推边为 19.47%，两类边的深度分布不同。差异备选使 C 更新占比从 15.2% 增至 26.5%，但单轴排序和总体成功数未优于原采样。三组 C 和 PUCT 分开保存，核心与任务保持不变。

## R197 多尺度远距离锚点触达与价值传播

[定点飞行实验和复现](portability197/README.md) 在原飞行器动力学上增加近、中、远三档稀疏终点任务。远档 608 次决策中，9 次粗层独立命中通过同状态纯细层和时间、位移复核，6 次改变了指令。完整算法到达 22/48，纯细层到达 30/48。续训 48 回合后，C 在首次单轴对照中的排序未改善。保留核心实现和原基准，另存两条续训流。

## R196 粗层近邻运动规律外推与计算资源替代

[配对实验和复现](portability196/README.md) 在 256 个飞行器起点检验近邻外推。细层 8 步、粗层 12 步时，相对相同深度关闭外推，粗链延长使最长建链记录平均增加 0.738 步，按来源动作重放只多匹配 0.030 步。相对原 12 / 12 基准，每步动力学预测减少 4.19%，CPU 增加 9.26%，首选命中由 22 变为 21，成功由 219 增至 223。保留正式配置和快照。使用 `RegionPlanner(env, cfg, engine="direct", direct_interpolation=True)` 可在直接动力学下启用粗层近邻外推，按 `cfg.interp_budget` 分配外推名额，仍关闭格内采样和粗层回补。

## R195 粗化效率与远端推演替代

[配对实验和复现](portability195/README.md) 在原 128 个起点复核三次粗化，格点仅减少 8.21%。86.40% 的相邻点在未粗化的维度上仍有差异。现有粗链最多借用细层末格多推一步。加入 64 个新起点后，细层限 8 步、粗层保留 12 步上限，平均每步动力学预测减少 5.77%，CPU 减少 3.83%，首选命中由 15 增至 16，成功由 163 增至 169。平均首选回报损失增加，暂未证明质量不下降。保留正式配置和训练快照。

## R194 推演深度与飞行成功率

[配对实验和复现](portability194/README.md) 保持每步 4,000 对动力学预测和 1.5 秒 CPU 上限。原 10 格点下，深度 12、14、16、24 的 1,922 次决策逐步一致。独立对照统一放宽为 24 个格点，深度从 12 增至 14 时，128 个起点的首步细层平均可重放时域从 7.37 增至 7.54 步，首选代表行为命中均为 9/128，安全完成数从 105 降至 103。64 个新起点的三项主要比较均未通过多重检验校正。保留 R193 默认参数及训练快照。

## R193 减少重复推演

飞行器直接动力学加权控制默认[复用已经核验的粗链前缀、投影行和相同的 C 先验](namp/replay.py)，每轮仍重新计算行为价值和 PUCT 排序。[配对测量和复现](portability193/README.md) 覆盖 128 个起点。粗层逐行推进减少 70.08%，整套优化的平均决策 CPU 从 119.71 ms 降至 101.32 ms。两组同为 111/128 成功，所有 1,953 次实际动作和 34,815 个候选分数一致。单独复用前缀在新起点首步只节省约 0.068 ms。传入 `reuse=False` 可使用原路径。

## R192 粗化收益来源与有效预测时域

[审计结果、逐步数据和复现](portability192/README.md) 覆盖两批各 64 个新起点、704 条对照轨迹和 1,142 条固定首行为复测。独立复核中，跨尺度共享区域价值把成功数从 45/64 提高到 58/64。首步最高分代表行为的排序准确率未见提高。第一批 256 轮中，最粗层 164 轮在根格中心命中失败锚点。固定方向在两批均未落后于自适应方向。核心代码和 C、PUCT 快照未修改。

## R191 飞行器高分行为加权平均

飞行器直接动力学规划默认用 [ActionBlend](namp/weighted.py) 替代连续行为拟合。细层扩散和最终执行都对高分代表行为加权，合成行为由动力学复核。[方法、逐步数据和复现](portability191/README.md) 覆盖 32 个新起点。两档预算下平均决策 CPU 耗时分别降低 42.8% 和 40.9%，安全完成数均从 29/32 变为 30/32。样本尚不足以证明成功率提高。

## R190 飞行器规划时间与重复计算审查

[审查结果与复现](portability190/README.md) 覆盖 R189 的 494 次规划。连续行为拟合占分项计时的 33.3%。独立复测中，复用方案的平均规划 CPU 耗时下降 13.06%，逐步决策摘要均一致。加入解析梯度后降幅为 26.41%，但有 22/32 条轨迹出现动作差异。两种临时方案均未写入正式规划器。

## R189 飞行器直接动力学推演

[结果与复现](portability189/README.md) 覆盖 32 个新起点和 R188 原起点。飞行器的区域规划器默认使用 [直接动力学](namp/direct.py)，沿实际到达的连续状态推演，取消格内自适应采样、粗层回补和插值。两档预算下，新起点的成功数均从 7/32 增至 28/32，每次尝试的动力学预测对数减少 83.2%。直算给出名义后继，未来随机风扰仍只在实际执行时加入。

## R188 区域批量查询与格点包含关系缓存

[闭环对照和复现资料](portability188/README.md) 覆盖 32 个新起点、128 个限时飞行回合。使用 `RegionPlanner(env, cfg, engine="mapped")` 时，区域写入只更新受影响的映射。普通区域查找减少 86.42%，1.5 秒和 3 秒预算下的配对 CPU 耗时分别下降 5.56% 和 5.03%。每档 342 次共同决策完全一致，成功均为 6/32。

## R187 跨实际动作继承区域价值

[继承与资源审计](portability187/README.md) 核对了 32 条飞行轨迹上的 6,280,667 次普通区域查询。279/331 次后续决策读到了前步写入的区域。部分重叠默认保留，两次真实动作之间无需重置价值或重复融合。切割后合并的平均存储内存约为保留重叠的 5.05 倍，合并仅用于需要不相交区域的快照。

## R186 矩阵缓存、C 输入共享与飞行器批量动力学

[实验报告和复现资料](portability186/README.md) 覆盖 32 个新起点、384 个限时闭环回合和 192 次独立首步审计。开启插值并对所有格点拟合时，3 秒档中批量版的每步配对 CPU 时间从 750.1 毫秒降至 713.1 毫秒，363 次共同决策的动作和动力学调用次数均一致，成功仍为 9/32。沿用 R185 仅根拟合时，耗时下降 7.31%，成功仍为 13/32。通过 `RegionPlanner(env, cfg, engine="batch")` 启用。选择 `cached` 可使用同样的缓存和逐个动力学预测，默认值保持 `matrix`。

## R185 区域版矩阵建链与重复计算审查

[复现和完整结果](portability185/README.md) 覆盖 32 个起点、三种后端和两档预算。RegionPlanner 现默认使用矩阵后端。3 秒下，参考与矩阵版的 375 次共同决策一致，按起点等权的单步 CPU 时间从 0.836 秒降到 0.487 秒。1.5 秒下，超时从 10 次降至 0 次，成功从 2/32 增至 11/32。额外的近似拟合保持可选。

## R184 区域赋值后的运动规律插值与动作拟合

[六组飞行器实验与复现](portability184/README.md) 在 64 个新起点完成两档预算、768 个闭环回合。3 秒下，关闭运动规律插值、只在根节点拟合，相对区域版基准的首步 CPU 时间降低 32.19%，成功从 8/64 增至 15/64。成功率差异未达到统计显著，严格有效时域也未延长。完全删除拟合再省 0.034 秒，改变了 7 个起点的首动作。本轮未改变默认配置。

## R183 增量补点与全量建图的等价性

[飞行器配对实验](portability183/README.md) 在 64 个新起点比较两个完整 NAMP 实现。每步 CPU 限制 1.5 秒时，超时从 45 次降至 1 次，成功从 2/64 增至 25/64。3 秒下两版均成功 26/64，增量版在共同决策上少用 25.91% CPU 时间。两档共同完成的 1,054 次决策中，根候选价值与最终动作逐项一致。[方法与复现](portability183/METHODS.md) 说明增量缓存的适用条件。

## R182 同格长下的多尺度收益分离

[固定初始格长的飞行器对照](portability182/README.md) 在 64 个新起点复用 R180 存档，每步 4,000 次调用。当 CPU 期限从 1.5 秒放宽到 3 秒，完整 NAMP 从 1 次成功增至 16 次，纯细尺度两组均为 23 次。3 秒下完整组首步名义深度更高，实际节点展开约为纯细组的 51 倍，未验证可执行时域和成功率优势。

## R181 高维格点压缩与重复建链

[初始格长、补点成本与 CPU 截止时间对照](portability181/README.md) 在 32 个新场景中复用 R180 存档。使用动作间距收紧前的格长，调用上限下成功数由 6 增至 13，未通过校正后的显著性检验。首决策展开量减少 12.9%，边处理量增加 19.2%。每步再限 1.5 秒 CPU，预加载后分别成功 1 次和 4 次。

## R180 高维连续悬停控制与粗化成本

[六自由度 MuJoCo 控制对照、时域重放及预算曲线](portability180/README.md) 使用 32 个配对场景。首决策平均链深由 3.00 增到 4.10 步，节点展开量由 32 增到 1,837 次。单步 4,000 次动力学调用上限下，完整 NAMP 成功 5/32，仅细层 6/32，CEM 32/32。补充放宽上限后，完整组成功 10/32，仍需独立验证。

## R179 时间分辨率、有效时域与库存控制

[两批种子、五组闭环及同状态滚动规划对照](portability179/README.md) 覆盖 640 条 NAMP 轨迹。限制时间粗化使第 8 步的严格前缀从 4.43 步提高到 5.58–5.65 步，未发现稳定的成功率增益。相同状态和逐步调用上限下，名义滚动规划命中率 69.73%，原始 NAMP 为 34.22%。

## R178 粗尺度计算资源与长期价值覆盖率

[15 组预算和深度对照、时域重放及成功率](portability178/README.md) 覆盖 960 条含噪库存轨迹。增加粗层格点明显降低图外概率，扩大深度没有提高成功率。第 8 步相同历史下，D48 最粗层平均展开 12.66 层，严格重放 2.86 步，基线 A12 为 4.28 步。

## R177 最早不可挽回行为定位与提前修复

[八组对照、预警信号与分叉回放](portability177/README.md) 在 128 次共同修复机会中，相对首次负分提前 1 步恢复 11 条，提前 4 步恢复 3 条。提前 1–4 步分别完成 9、11、11、11 条含噪轨迹，顺序复核完成 13/64 条。固定提前量未稳定改善选档或成功率。核心与学习存档未改。

## R176 长期失败归因与后续行为修复

[五组闭环、逐步归因与修复见证](portability176/README.md) 在 114 次首行为可行、后续才断路的共同案例中，首个负分处复核两档恢复 6 次，78 次触发过晚。单档改选和评分骤降回退各完成 15/64 条含噪轨迹，顺序复核完成 13/64 条。配对结果未确认成功率提升，核心与学习存档保持不变。

## R175 首查优先与趋势分配

[六组闭环、负修正归因及跨批次核对](portability175/README.md) 在 32 个新种子的两条训练流中，顺序复核成功 16/64 条，均分预算 14/64 条，动态分配 11/64 条。相同决策点上，动态组比均分组新增的 83 次首查负修正中，73 次直到后续动作才失去名义安全路径。

## R174 双档预算分配与有效推演时域

[五组闭环、短层偏差与首查行为转负时刻](portability174/README.md) 在 256 个相同决策点上，同步加深和预估成本均有 241 次能比较两档，仅 30 次两档完整达标。两组闭环各成功 9/64 条，顺序复核和均分预算各成功 15/64 条。预估成本比同步加深平均每步少用 15.40% 的调用。

## R173 条件双档复核与回退

[五组闭环、首次分歧与分时段计费](portability173/README.md) 在 32 个新种子的两条训练流中，条件双档完成 13/64 条，原始 NAMP 完成 9/64 条。配对成功率差的 95% 区间包含零，平均每步计费为原始组的 6.08 倍。条件双档与固定双档首次调档不同的 57 对轨迹中，29 对在分歧前已无安全续路。

## R172 行为价值可比性与动态复核

[调度对照、估值误差和完成档数分析](portability172/README.md) 在 256 个相同决策点中，动态复核比固定双档少 30 次未复核档入选，最优命中由 82 次增至 90 次。闭环成功 13/64，基线和固定双档均为 15/64。限制候选范围在查完一档和两档时效果相反。运行 `python -m benchmarks.schedule172` 与 `python -m benchmarks.schedule172_budget` 核对。

## R171 固定首行为与后续重选

[四组对照、可行路径和双档复核](portability171/README.md) 在 65 个新反例中，逐步重选恢复 2 条名义安全路径。双档复核与基线均完成 9/64 条闭环，最优命中从 95/256 降至 70/256。第二档复核改变了 91 次选择，其中 89 次最终选中未复核档。运行 `python -m benchmarks.reselect` 和 `python -m benchmarks.reselect_rivals` 核对。

## R170 未赋值后继与优先续推

[四组对照、截断路径和闭环复核](portability170/README.md) 在 252 个相同决策点，优先续推使最优命中从 89 次降到 73 次，闭环完成 12/64，基线 13/64。90 次实际续推中有 67 次首档可行、历史前缀结束时已无安全路径。保留原核心，运行 `python -m benchmarks.tail_audit` 核对。

## R169 逆向行为价值高估与安全可行性

[回传来源、格内共享与首次失去安全路径](portability169/README.md) 到达状态组的 88 个名义必败节点中，86 个选中动作仍为正 Q。39 个有路误选的动作中，35 个直接后继的读写位置相同，旧值均在未赋值处截断。另逐条验证 120 条失败轨迹的替代路径。运行 `python -m benchmarks.reverse_audit` 核对。

## R168 跨轮次价值继承与最终排序

[缓存读取、失败贡献与逆向改选](portability168/README.md) 复核上轮 57 次末轮换档，全部完整读回了更早轮次保存的价值。22 次最后同档触及失败的案例中，逆向改选后 16 次仍无名义安全续路。新种子闭环到达状态组完成 8/64，原版 0/64。运行 `python -m benchmarks.inheritance_audit` 核对。

## R167 格内到达状态与闭环安全性

[四组对照与预算审计](portability167/README.md) 在新库存轨迹中，保留具体到达状态的实验组完成 10/64，原版为 0/64。平均每步预测调用增加约 13%，高风险行为的失败漏报仍多。正式核心和训练存档保持不变。运行 `python -m benchmarks.arrival_audit` 核对。

## R166 推演深度、格点量化与逆向行为可信度审计

[时域、量化、换档安全性与预算对照](portability166/README.md) 在新种子的 223 轮同首档比较中，最粗层比细层多展开 4.39 层，平均多重放 0.37 个物理步。要求来源细格也相同时，最粗层前缀短于细层。单独将深度上限从 12 增至 24，两个预算下均未改变调档命令。运行 `python -m benchmarks.horizon_audit` 核对。

## R165 根行为覆盖与历史刷新审计

[独立扩散、同迭代数对照与新种子复核](portability165/README.md) 在原主过程第 8 步之后，比较五档独立各补算 3 轮与自由补算 15 轮。新样本均命中 16/64，独立组动力学调用多 49.85%。后继刷新和失败接触增多，未确认平均决策损失下降。运行 `python -m benchmarks.root_audit` 核对。

## R164 长期价值传播路径审计

[失败信号与首选反转报告](portability164/README.md) 在 R163 同一批 822 次决策上审计四个尺度。同源投影保留失败概率。第 8 步 50 次误选中，47 张末轮细图包含失败转移，固定执行档后 10 次能接触失败，45 次在检查的各轮各阶段均未把最优档排到第一。报告列出其余 5 次反转的具体位置。运行 `python -m benchmarks.failure_trace` 核对。

## R163 长期价值回传与行为排序审计

[库存审计报告与复现](portability163/README.md) 从 R162 两条训练流恢复 C 网络和 PUCT，在 32 个新种子上运行完整 NAMP。822 次决策的候选集均含全部五档命令。备货期 310 次决策中有 285 次在第一轮就观察到粗层对细层 Q 的影响，最终命中最优命令 100 次。第 8 步的排序错误最值得继续检查。运行 `python -m benchmarks.return_trace` 核对。

## R162 长期续训与同预算对照

[实验报告、长期存档与复现](portability162/README.md) 在六项任务的两条训练流上继承 R161 的 C 和 PUCT。续训前、可靠性反馈 32 回合、原反馈 32 回合、原反馈同调用上限的安全轨迹数依次为 67、77、76、72，每组 144 条。三项配对回报差的 95% 区间均含零，尚未确认新反馈有稳定优势。[随机库存诊断](portability162/INVENTORY.md)进一步检查需求高峰前的调档时机。运行 `python -m benchmarks.endurance` 复查。

## R161 有效样本调度与反馈可靠性

[实验报告、续训存档与复现](portability161/README.md) 在六项任务中复用 C 和 PUCT，使用 `ReliableConfig` 优先采集前两轮首次粗化，按三组共同扰动的回报差和稳定性加权。两组各续训 48 回合，有 C 更新的回合从 32 增至 42。R161 与续训前相比，20 个有效方向对的排序未变，全程安全数均为 38/72。训练模型调用量达到原方案的 3.19 倍。运行 `python -m benchmarks.reliable` 核对。

## R160 粗化方向的决策时机与有效训练样本

[审计报告与复现](portability160/README.md) 在六项任务的 59 个自然到达状态上完成 339 对方向比较，复核 455 条历史训练标签。第二轮首次粗化的平均影响最大，但原选在 59 次比较中输给备选 35 次。可更新记录的 79.6% 到第二步或以后才出现动作分歧。保留原 C 和 PUCT，未修改核心或续训。运行 `python -m benchmarks.timing_audit` 核对。

## R159 方向覆盖、扰动复测与自然状态验证

[实验报告与复现](portability159/README.md) 在六项任务上新增 1,400 条分支轨迹。两次扰动均值使成对误判损失下降约 20%，在 22 个自然到达的状态上未观察到稳定的选向收益。仅 3 个状态在本次单点干预下因方向不同而改变安全率。原 C、PUCT 及规划器保持不变。运行 `python -m benchmarks.direction_audit` 核对。

## R158 C 网络输入信息离线对比

[对比报告与复现](portability158/README.md) 在原存档上核对 192 个回合，增加 48 个新状态、480 条十方向对照轨迹。格内位置能区分 26 组同格输入，但新增信息没有稳定降低十方向选错损失。只在离线拟合中比较五组输入，未修改规划器或训练存档。运行 `python -m benchmarks.input_comparison` 核对。

## R157 C 网络输入与训练标签审计

[审计报告与复现](portability157/README.md) 重建 455 条历史方向比较，核对 192 个回合的存档摘要。同格状态在输入完全相同时可能偏好不同方向。额外的热储能扰动复测确认了固定状态下的偏好翻转。该轮没有修改算法或训练存档。运行 `python -m benchmarks.input_audit` 回放。

## R156 多时距方向排序与双向价值校正

[六项仿真报告与复现](portability156/README.md) 在 R155 同流存档上完成 192 回合续训，其中 146 个有效。库存精确审计的动作估值平均绝对误差下降 3.3%，但执行动作的平均损失增大。冻结测试成功数从 49/96 变为 47/96，独立方向测试未显示排序改善。[统一参数与入口](experiments/ranking.py) 使用 `RankingConfig`。运行 `python -m benchmarks.ranking` 核对结果。

## R155 随机扰动与自动学习检验

[实验报告与复现](portability155/README.md) 在四个新任务上关闭场景前瞻评分与安全复核。128 个续训回合中 91 个产生非零反馈。精确库存审计中动作价值高估幅度降低 7.9%，低估增加。A 流成功数由 22/32 升至 23/32，B 流保持 23/32。独立方向比较未显示排序改善。统一配置见 [experiments/learning.py](experiments/learning.py)，运行 `python -m benchmarks.learning` 核对。

## R154 价值高估与跨精度融合

[实验报告与复现](portability154/README.md) 记录六项仿真、72 回合双流续训和 208 条冻结轨迹。新初态通过数由 36/48 提高到 45/48。原始价值仍有高估，带相同物理边界检查的两步策略达到 47/48。用 `python -m benchmarks.risk` 核对。实验统一配置见 [experiments/risk.py](experiments/risk.py) 中的 `CFG`，普通 `Config()` 保留 R153 行为。

## R153 逐轮搜索和多尺度价值继承

[实验报告与复现](portability153/README.md) 记录了动态路径、格点对齐、轨迹归因及同状态误差。默认 `Config()` 在每次完整迭代和补算中重新搜索。固定路径和逐轮搜索均完成 44/48 个新初态。完整训练与冻结评测使用 R152 的四个任务和两条存档流。运行 `python -m benchmarks.adaptive` 核对。

## R152 价值回传与动作排序

[逐层误差与闭环试验](portability152/README.md) 重放 20 个旧失误和 377 个新早期决策。同一份 A 存档增加两步物理前缀与限幅残差后，新初态完成数从 26/64 提高至 59/64。两条流分别续训后为 58/64 和 59/64。运行 `python -m benchmarks.layer_report` 和 `python -m benchmarks.calibrated` 核对。

## R151 有界奖励与短窗口锚点

[价值尺度与闭环仿真](portability151/README.md) 在原四项任务上把锚点窗口缩至 6 步，分离安全和失败的轨迹回报。原 14 对轨迹中偏好失败的组数从 5 降至 0。主分支在 48 个新初态上完成 25 例，低于原方案的 39 例。保留 R150 性能参照和两条 R151 续训末态。用 `python -m benchmarks.bounded` 核对。

## R150 预测状态与联合锚点

[两条续训流和同锚点对照](portability150/README.md) 在原四项动力学下比较 64 个新初态，保留全部训练存档。原方案完成 12 例，更新场景适配后、追加训练前完成 47 例，两条流续训后分别完成 46 和 47 例。使用相同前瞻奖励的一步贪心完成 59 例。运行 `python -m benchmarks.preview` 核对。

## R149 长期依赖与多尺度控制

[四项仿真与可行性核查](portability149/README.md) 在生产爬坡、储能跨峰、建筑蓄热和车辆跟驰上复用 R148 的 C 与 PUCT。核心参数统一，每项续训 6 回合。80 个初态中 76 个可解，续训后完成 12 个。提供关键动作及替代轨迹。安装导航依赖后用 `python -m benchmarks.horizons` 和 `python -m benchmarks.horizon_witness` 核对。

## R148 五类新仿真任务

[迁移、续训与对照结果](portability148/README.md) 复用 R147 的规划配置，在倒立摆、两关节机械臂、温控、电池削峰与延迟补货上分别迁入同维 C 和 PUCT。每项续训 5 回合，保留 400 条评测的结果。安装导航依赖后用 `python -m benchmarks.diverse` 核对。

## R147 统一配置跨场景评测

[跨场景适用性](portability147/README.md) 比较同一配置下的单罐、双罐、局部停靠与四门扰动飞行。各自续训 3 回合，分别在 12 个新初态上冻结比较。四个任务均有成功轨迹，追加训练收益尚不稳定。安装导航依赖后运行 `python -m benchmarks.portability`。

## R146 联合锚点与动作排序

[六步局部诊断](navigation146/README.md) 包含 72 个独立初态、432 条闭环轨迹和 648 个代表首动作的精确参考。标准联合锚点 NAMP 停靠 48 次，单尺度 38 次，同锚点一步控制 59 次。任务适配本身对表现有重要影响。

## R145 六步惯性避障与停靠

[精确价值与调用量审计](navigation145/README.md) 从 R132 平面存档继续训练 6 回合，在 48 个新初态上核对 432 个首动作价值。完整 NAMP 相比直接穷举减少 93.0% 的首步模型调用，但用量为运动学剪枝精确求解的 2.33 倍。标准预算停靠 26/48，单尺度与补充的大预算闭环各为 30/48。复现需安装导航依赖。

~~~bash
python -m benchmarks.inertia
python -m benchmarks.inertia_follow
~~~

## R144 无人机配对验证

[实验结果与复现](navigation144/README.md) 包含 24 条新赛道、144 条在线轨迹和 24 组离线可行动作。完整 NAMP、单尺度、CEM 960 和 MPPI 类 960 分别完赛 7、4、12 和 15 条。该任务目前未显示模型调用优势。详见[配对分析](navigation144/paired.csv)与[理论边界和研究设计](navigation144/study_plan.md)。

~~~bash
python -m benchmarks.flight_comparison
python -m benchmarks.flight_witness
~~~

## R142 有体积无人机的长通道压力测试

[安全余量、配对结果与复现](navigation142/README.md) 覆盖 54 条六门、八门与十门随机赛道。机身使用半径 10 cm 的球形包络，执行端加入质量、增益、风力扰动和 50 ms 指令延迟。完整 NAMP 从 R141 末态恢复 C 和 PUCT，连续训练 9 个回合。安装导航依赖后可重放全部 90 条冻结轨迹和训练记录。

```bash
python -m benchmarks.flight_clearance
```

## R141 四门窄道的换向状态、锚点和预算

[配对试验与复现](navigation141/README.md) 从 R140 Error 末态启动，用 16 个新种子比较无扰动与带扰动的四门通道。新配置考虑过门后的速度方向和滚转，使用完整 NAMP。另有 36 与 72 点预算试验、4 个连续训练回合和训练后复测。安装导航依赖后可执行以下命令核对存档。

```bash
python -m benchmarks.flight_turns
```

## R140 随机门位、四道窄门与动力学扰动

[配对结果和续训存档](navigation140/README.md) 覆盖 8 个扩大范围的初态、4 档场景和 2 套完整 NAMP 配置。评测从同一 R139 存档恢复，另用两条独立训练流继续更新 C 与 PUCT。安装导航依赖后可重放全部评测、训练轨迹及成对反馈。

```bash
python -m pip install -e ".[navigation]"
python -m benchmarks.flight_trials
```

## R139 完整 NAMP 的无人机配置筛选

[配对仿真与复现](navigation139/README.md) 在原生规划器中比较三种状态表示、门奖励与沿途联合奖励、两档支持度惩罚和不同细图预算。冻结评测复用同一 C 与 PUCT，单独记录训练流。此实验没有修改通用规划器和原场景的默认值。

```bash
python -m pip install -e ".[navigation]"
python -m benchmarks.flight_screen
```

## R138 无人机过门锚点

三道门使用非终止锚点。门中心即时奖励默认为 0.30，向门框连续衰减，过门后继续规划。碰撞仍为 −1，最终目标仍为 +1。[公式、配对仿真与复核](navigation138/README.md) 区分过门精度与整段成功率。

以下命令分别重放已记录的动作、从 R137 的 C 和 PUCT 末态继续训练，以及复核新批次。需要先安装仿真依赖。

```bash
python -m pip install -e ".[navigation]"
python -m benchmarks.gate_anchors
python -m experiments.credit runs/r138 --source navigation137 --first 132129 --count 8
python -m benchmarks.credit runs/r138 --source navigation137 --first 132129 --count 8
```

## R137 方向归因与继续训练

默认 `Config(paired_feedback=True)`。在项目根目录执行以下命令，或在 PyCharm 中选择同名模块。安装仿真依赖后，用 `experiments.credit` 在独立目录复现 R137，用 `benchmarks.credit` 重放实际轨迹与对照动作并检查训练连续性。最后一条从已保存的 R137 末态继续训练新初态。

```bash
python -m pip install -e ".[navigation]"
python -m experiments.credit runs/r137 --gate-anchor-peak 0
python -m benchmarks.credit runs/r137
python -m experiments.credit runs/next137 --source navigation137 --first 132129 --count 8 --gate-anchor-peak 0
```

[实验记录与冻结评测](navigation137/README.md) 使用 24 层扩散上限和最多 4 级精度。训练与评测均从已有 C 和 PUCT 载入。历史实验入口显式使用旧反馈。新存档保留原始树，成对收益另存，复现旧实验时请使用对应历史快照。仿真副本要求环境可深拷贝、转移可复现且不触发外部设备。

## 建图时保存每层概率

[细图构建](namp/fine.py) 和 [固定图扩散](namp/diffusion.py) 共用 `ForwardChain.advance`。在 PyCharm 中单步越过 `active, finest, fine_chain = fine.build(self, root)`，展开 `fine_chain["layers"]` 即可查看根层到末层的概率。每个字典的键是当前图内的节点编号，用 `finest.points[i]` 查看坐标。示例见[阅读指南](READING.md#查看每一层的概率)。

在 [Planner.plan](namp/planner.py) 中，外层 `iteration` 控制完整迭代，内层 `level` 每次粗化一级。每轮从细链开始，选一次方向就建一张粗图并在该图上扩散。下一次选择读取刚得到的粗链。最新配置在下轮重新选尺度，历史复现实验使用 FixedConfig 保留首轮路径。分层概率仅保留在内存，持久化存档保留学习状态。

内部函数 `search.choose_direction(planner, graph, chain)` 只负责选择一级方向，返回一条选择记录或 `None`。`frontier.find_additions` 只返回待补样本，补点后的重建也在 `Planner.plan` 中。公共接口 `run_episode` 保持不变。

## 格内均匀采样

默认的 `Config()`、`scenarios.walkthrough` 和 `scenarios.run` 都使用均匀采样。对最细格点的每个连续维度，在中心两侧各半个格长的区间内等密度抽样。离散相位等 `fixed_axes` 维度保持原值。同一格点的不同动作使用相同的起点，两组样本分别用于估计与验证。[sampling.bank](namp/sampling.py) 通过 NumPy 批量生成起点，仅补抽无法还原或落到其他格点的样本。

均匀模式跳过高斯逆变换和格内偏移校正。真实转移记录、可选 B 模型残差修正、C 网络及 PUCT 续训保留。旧配置若显式设置了 `gaussian_sigma`，删除该参数或改为 `None` 即可切换。日志中 `uniform_source_draws` 是两组新增的有效样本总数，`uniform_cells` 是建立样本缓存的格点数。

**历史复现**　R129 至 R131 的原始结果使用截断高斯采样。`benchmarks.replay`、`benchmarks.check_r131` 和历史批量实验入口 `experiments.train`、`experiments.paired` 显式指定当时的 `gaussian_sigma=1/6`。下文的历史指标均对应旧分布。新旧分布可共用存档格式，比较两者时请从相同快照出发并分开保存工作存档。

## 方向搜索与续训

| 阅读位置 | 负责的计算 |
|---|---|
| [attention.py](namp/attention.py) 的 `adaptive_input` | 保留全部首达格点，压缩远处坐标，附加当前尺度和场景提供的相对目标与运动特征 |
| [search.py](namp/search.py) 的 `choose_direction` | 使用完整候选表，合并旧树中同一方向的历史以修正 C 先验 |
| [puct.py](namp/puct.py) 的 `rank` | 训练按成对收益均值与探索项排序，冻结评测按均值排序，同分优先选高先验 |
| [episode.py](namp/episode.py) 的 `_run_window` | 选择一个抽查步，保存对照副本，继续真实轨迹直至窗口结束 |
| [feedback.py](namp/feedback.py) 的 `compare` | 在副本中只替换一级方向，重新规划后续动作。只为被比较的两方结算，平局不更新 C |

`branch_reward` 保留用于历史比较。实际训练信号见 `windows[i]["pair"]["advantage"]`。没有独立备选时 `pair` 为空。主轨迹试算记在 `calls`，对照和额外前瞻的全部动力学调用另计入 `metrics["pair_calls"]`。

## 安装或从 1.3.2 升级

C 网络现在使用 PyTorch。保留原有工作存档，直接在原虚拟环境中安装更新后的依赖。Windows 下如果已在项目根目录创建 `.venv312`，可在 PyCharm 终端运行

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements-replay.txt
.\.venv312\Scripts\python.exe -m scenarios.walkthrough
```

调试配置继续选模块名 `scenarios.walkthrough`，工作目录选项目根目录。示例和回放采用 CPU 双精度。小矩阵推理可在启动前设置 `OMP_NUM_THREADS=1` 和 `OPENBLAS_NUM_THREADS=1`。项目不会自行修改进程的线程数。

- [attention.py](namp/attention.py) 使用 PyTorch 的多头注意力、层归一化、线性层、交叉熵、自动求导和 SGD。保留 4 个头、24 维隐藏层、无偏置注意力和原有梯度范数上限。
- [coordinates.py](namp/coordinates.py) 使用 SciPy 的 cdist 批量计算邻居距离。[fine.py](namp/fine.py) 用 SciPy 的 L-BFGS-B 优化连续动作。
- 存档使用压缩 JSON。新版可载入格式 1，增加成对节点后保存为格式 2。加载时将旧矩阵转为 PyTorch 的权重布局，写入时反向转换。保留 C、树、成功方向历史和更新计数。无需清树或重新训练。

## 历史高斯实验回放

```bash
python -m unittest discover -s tests -v
python -m benchmarks.check_r131 --first-only
python -m benchmarks.check_r131
python -m benchmarks.replay
```

`benchmarks.replay` 核对 R129 的九条历史训练流。本次 60 个案例共 625 步通过核对，C 末态最大绝对误差为 `1.11e-16`。

`benchmarks.check_r131` 默认核对 R131 的 check 组，可用 `--arm` 指定其他组。`--first-only` 只核对每条训练流的首例，不比较整条流的最终权重。旧 baseline 未记录复核字段，脚本先确认复核调用为零、动作未被复核改动，再比较其他记录。

跨库计算的末位舍入会改变 C 和整份存档的哈希值。逐步决策日志、环境结果、调用次数、PUCT 摘要和训练计数仍须一致。首次加载和跨案例接续要求完整摘要匹配。完整回放还分别核对新旧末态文件与各自的摘要，逐项比较所有字段，仅 C 权重允许绝对误差不超过 `1e-12`。若要求与旧版每例的历史摘要也完全相同，可加 `--strict-digest`。按位复现旧实现请使用 [65039a1](https://github.com/nrz123/NAMP/tree/65039a14ca3395ddafaade828c302ae26aab216a) 及其依赖。

使用 Python 3.12.16、PyTorch 2.10.0 CPU、NumPy 2.3.5 和 SciPy 1.17.0 从九份 R130 快照回放 check 组，60 个案例共 654 步通过核对。C 末态各权重的最大绝对误差为 `1.11e-16`。动力学调用 403,162 次，粗图构建 5,800 次，与 1.3.2 一致。历史 JSON 中 11,032 次粗图构建记录来自精简建图前的 R131。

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

## MuJoCo 导航测试

[二维惯性避障与无人机通道实验](navigation132/README.md) 包含配对结果、轨迹和两个场景各自的 C 与 PUCT 存档。在工程根目录运行下列命令即可核对历史轨迹，最后一行从本批末态续训。原储罐环境无需安装 MuJoCo。

```bash
python -m pip install -r requirements-replay.txt mujoco==3.3.7
python -m benchmarks.navigation
python -m experiments.navigation runs/nav_next --first 132009 --count 8
```

[R133 窗口覆盖与格点预算诊断](navigation133/README.md) 复核了 R132 的 16 条完整轨迹，在无人机新初态上测试了四种窗口与格长组合。使用 `python -m benchmarks.coverage` 核对训练连续性并打印汇总。

[R134 持续训练与冻结评测](navigation134/README.md) 接续 R133 的原配置无人机分支。使用 `python -m experiments.continuation runs/next134 --first 132049 --count 32` 可从 R134 末态继续，之前的对照与储罐存档保持独立。

### R135 无人机加深搜索

在项目根目录执行以下命令。第一条从 R134 末态连续训练 64 回合，并在同一组 8 个留出初态上分别评测训练前后的快照。第二条核对这批标准实验的动作、存档和回传记录。

```bash
python -m experiments.deeper runs/r135
python -m benchmarks.deeper runs/r135
```

| 参数 | R134 | R135 | 含义 |
|---|---:|---:|---|
| `--count` | 32 | 64 | 本批新增训练回合 |
| `--depth` | 12 | 24 | 各尺度单条链的推演上限 |
| `--max-scales` | 3 | 4 | 含最细层的尺度数上限 |
| `--budget` | 14 | 28 | 细图初始格点预算 |
| `--budget-cap` | 18 | 36 | 细图扩容上限 |

在 PyCharm 里选模块名 `experiments.deeper`，参数填 `runs/r135`，工作目录选项目根目录。在 [Planner.plan](namp/planner.py) 的 `passes.append` 处查看 `depths`，从左到右对应最细到最粗各链到达的最后一个非空层，根层记为 0。此历史实验仅首轮完整迭代选方向，之后两轮沿用尺度并按更新后的价值重建链。某条链提前终止或所有维度已到粗化上限时，实际层数会少于上限。

训练使用初态 132049 至 132112，评测固定使用 134001 至 134008。每个轨迹窗口正常更新 C 与 PUCT，每完成一个回合原子保存 `progress.json.gz`。中断后重跑原命令即可，未完整保存的回合从头重演。更换参数要用新目录。下一批可执行 `python -m experiments.deeper runs/next --source runs/r135 --first 132113`。训练存档与评测副本相互隔离。

[R135 训练末态与冻结评测](navigation135/README.md) 提供已完成的 64 回合日志和可直接接续的 C、PUCT 快照。直接核对存档用 `python -m benchmarks.deeper`。从本批末态新增训练用 `python -m experiments.deeper runs/next135 --source navigation135 --first 132113`。

### R136 根动作覆盖与按需补算

从 R135 末态训练下一批 8 个无人机初态，可在 PyCharm 里选择模块名 `experiments.root_coverage`，参数填 `runs/r136`，工作目录选项目根目录。中断后重跑原命令即可。第二条命令重算旧版对照的根动作评分，第三条核对整批轨迹、存档与指标。

```bash
python -m experiments.root_coverage runs/r136
python -m benchmarks.root_coverage runs/r136 --reference
python -m benchmarks.root_coverage runs/r136
```

[实验配置](experiments/root_coverage.py) 在 R135 的基础上启用两个通用选项。默认 `Config()` 保留旧实验行为，其他环境可通过 `Config(root_extra_iterations=10, independent_interp=True)` 启用。

- [Planner.plan](namp/planner.py) 在该历史实验中先做 3 次常规迭代，只有第一轮选粗化方向。每次回传后，`passes[-1]["missing"]` 按候选动作顺序记录普通后继仍缺价值的概率质量。锚点和已停止的事件不需要再查值，明确写入的零价值也算已赋值。覆盖只说明后继有可查的价值，无法保证估计准确。
- [policy.next_root_action](namp/policy.py) 优先补代表动作，再补拟合动作。同类中先选补算次数较少的动作，再按缺值质量和 Q 从高到低选择。补算沿用首轮尺度，完整执行建链和回传，最多追加 10 轮。补齐后立即停止。每轮的 `target` 仅指定细链从根点出发的动作，其他格点、回传和最终执行仍各自选动作。
- [细图构建](namp/fine.py) 保留待补的连续动作，避免重新拟合后换掉目标。根点一层容纳不下全部后继时，补算先接纳未赋值的点。若到上限仍缺值，仅在最终选动作时按未赋值概率乘以一步折扣扣分，相当于暂用 −1 估值，不写回价值表。R136 当时保留了停滞保护和两步复核。
- [粗层建图](namp/abstraction.py) 允许每张粗图独立增加最多 4 个插值点。细图上限仍为 36 个格点。新增推演不增加方向搜索记录，仍按每 4 步或遇到终止事件向 C 和 PUCT 结算。

[R136 实验记录与训练末态](navigation136/README.md) 包含旧版对照、新版续训前后评测和根动作覆盖统计。可运行 `python -m benchmarks.root_coverage` 核对。如需继续使用 R136 的旧反馈，命令为 `python -m experiments.root_coverage runs/next136 --source navigation136 --first 132121`。R135 末态仍保留，可用于复查新版续训前的表现。

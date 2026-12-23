# 从一次决策读懂 NAMP

建议先跟踪一个问题。双罐当前有两个并列最高分的动作，为什么程序先选了 `-0.5`，最后却执行 `+0.5`？

在工程根目录运行 `python -m scenarios.walkthrough`。演示启用执行前复核，沿用 R130 低液位 rep2 快照，用均匀采样运行案例 435100，退出时删除临时存档。首次运行的依赖见 [README](README.md)。在 PyCharm 中可把运行目标设为模块 `scenarios.walkthrough`，工作目录设为项目根目录。

## 第一遍只跟踪一个真实动作

1. 打开 [walkthrough.py](scenarios/walkthrough.py) 的 `main`。输入为环境、配置、工作存档路径和只读起点。输出中的 `windows[0]["steps"][0]` 是第一次实际行动的记录。
2. 进入 [episode.py](namp/episode.py) 的 `run_episode` 和 `_run_window`。先在 `decision = planner.plan()` 处暂停，单步越过这一行。此时已完成三轮推演，`env.steps` 仍为 0。
3. 查看 [planner.py](namp/planner.py) 中的 `Decision`。看 `candidates` 找到各动作的 Q，看 `verification` 了解复核过程，看 `action` 确定将执行的动作。越过 `planner.execute(decision)` 后，`env.steps` 才变成 1。

具体计算见 [tanks.py](scenarios/tanks.py) 的 `Dual.next_state`。初始状态为两罐液位与相位，约为 `(0.515281, 0.453841, 5)`。两个动作的 Q 均为 −0.001。候选顺序让 −0.5 先入选。它的普通后继有 100% 的概率质量尚未赋值，触发了 [policy.py](namp/policy.py) 的 `verify_execution`。

| 第一步动作 | 第一步后 A 罐液位 | 下一步 A 罐尽量多进水后的液位 | 复核结果 |
|---|---:|---:|---|
| −0.5 | 0.515281 | 0.515281 + 1.2 − 2.1 = −0.384719 | 无法避免 A 罐耗尽 |
| +0.5 | 1.115281 | 1.115281 + 1.2 − 2.1 = 0.215281 | 下一步取 +1 时两罐均安全 |

这里第二步仅用于试算。实际只执行 +0.5，得到 `(1.115281, 0.453841, 0)`，然后重新规划。复核只枚举第二步代表动作，通常不能从 `no_witness` 推出所有连续动作都不可行。本例额外利用泵的上限验证了这一点。通用配置默认关闭复核，check 组启用。

## 第二遍进入 Planner.plan

先区分三个量。**V** 是格点已有的价值，**Q** 是在该格点采用某个动作的估计价值，**advantage** 是走完一个窗口后才得到的原方向相对备选方向的收益差的一半。

| 完整迭代 | 调用方向搜索 | 细、中、粗图节点数 | 根格点 V 的变化 |
|---|---|---|---|
| 1 | 是 | 6、6、6 | 0 → −0.222723 |
| 2 | 是 | 2、2、2 | −0.222723 → −0.179094 |
| 3 | 是 | 5、5、5 | −0.179094 → −0.165518 |

调试时在 `regression.coarse_to_fine(self, levels)` 处暂停三次。每次比较 `path`、`graph.points` 和 `graph.store`。本步初始格长为 `(0.3, 0.3, 0.25)`。首轮粗化指数依次为 `(0,2,0)` 和 `(0,3,1)`，各维格长为初始格长乘以 2 的对应次幂。

**每轮重新选尺度。** 第二轮得到 `(0,2,0) → (2,3,2)`，第三轮重新选中第一轮的路径。补点重建只沿用本轮的路径。若根动作覆盖不足，追加的每次完整迭代也会从细链重新选方向。

在 [inheritance.py](namp/inheritance.py) 的 `attach` 查看 `grid` 和 `graph.hints`。以一维整数细格为例，直接扩大四倍后，坐标 0 覆盖 −2、−1、0、1。连续扩大两次两倍后，坐标 0 覆盖 −3、−2、−1、0。两个键分别为 `((4,), (2,))` 和 `((4,), (3,))`。第二项记录逐层取整的偏移。

- 完整回传表 `planner.value_cache` 供相同划分的下一轮选行和动作拟合使用。跨划分的提示只在 `plan_select` 中参与选行，不算作根动作已有覆盖。
- `prepare` 在前向链冻结后清除提示。从 `memory.local` 读取独立备份，它只按本层行为回传。正式计算从同一份旧本层表出发，再接收本轮相邻粗层回传。
- `commit` 只保存有本层更新的点，避免没有本层更新的父值在多轮间反复被当作新证据。可在 `_inherit` 中查看 `sign_conflicts`，当本层已有非零值与父值异号时跳过该次传值。

### 逐级跟踪两次粗化

在 [Planner._build_levels](namp/planner.py) 的 `credit = search.choose_direction(self, graph, chain)` 处设断点。案例 435100 的第一次真实决策中，这个断点在三轮中各命中两次，下表展示第一轮。每次先看 `graph.exp` 和 `chain["layers"]`，再按 F8 查看 `credit.direction`。

| 内层循环 | 送入 C 的链 | 本次指数增量 | 建图使用的累计指数 |
|---|---|---|---|
| `level == 0` | 细链，指数为 (0,0,0) | (0,2,0) | (0,2,0) |
| `level == 1` | 第一次粗化得到的链，指数为 (0,2,0) | (0,1,1) | (0,3,1) |

在 `levels.append(graph)` 处再设一个断点，单步越过接下来的 `chain` 赋值，查看新链。三轮迭代各粗化两次，这一行共执行六次。若粗层发现需要补充的细格点，`for scale in path` 会在补点后依次重建粗图，沿用刚才的累计指数。最后在 `regression.coarse_to_fine` 里查看参与回传的链。

### 查看每一层的概率

在 [Planner._build_levels](namp/planner.py) 的 `active, graph, chain = fine.build(self, self.plan_root)` 处按 F8，按 Alt + F8 查看 `chain["layers"]`。此时 `graph` 和 `chain` 指向最细层，进入粗化循环后会指向正在处理的尺度。案例 435100 第一次真实决策的第一轮完整迭代得到以下结果。列表下标表示扩散深度，字典把图内节点编号映射到首达概率。

```python
[{0: 1.0}, {1: 1.0}, {2: 0.5}, {3: 0.4375}, {4: 0.4375}, {5: 0.4375}]
```

想看格点坐标时，可在同一个断点执行下列表达式。

```python
[{graph.points[i]: p for i, p in layer.items()} for layer in chain["layers"]]
```

本例根格点为 `(2, 1, 20)`。最终有 0.5625 的概率质量命中失败锚点，0.4375 因重复到达而停止。每一层只存该层仍在传播的概率，停止的质量累计在 `events` 中。不同层不能直接相加当作一次概率分布。

| 变量 | 用途 |
|---|---|
| `chain.mass` | 在 [fine.build](namp/fine.py) 循环里查看这一层待展开的节点和概率 |
| `chain.layers` | 在 [ForwardChain.advance](namp/diffusion.py) 中，先保存本层字典，再为下一层生成新字典 |
| `chain["layers"]` | 包含根层和所有非空到达层。若达到深度上限，还有一层已到达但尚未展开的节点 |
| `chain["paths"]` | 只列出实际展开的节点编号。回传逆序遍历这些层，避免额外更新尚未展开的末层 |
| `chain["arrivals"]` | 汇集各格点的首达概率，供 C 网络计算自适应窗口 |

新格点按预算分配编号，概率相同时按原先入图的来源顺序决定。正式链按转移的遍历顺序保存，保证同层回传顺序不变。最终拟合替换了已展开的转移行，或原先未纳入的目标后来入图时，按最终细图重新扩散。`fine_chain_reuses` 统计直接采用建图结果的次数，`fine_chain_rebuilds` 统计按最终细图重新扩散的次数。粗层后续若请求补点，会生成新图，原图的缓存对新图无效。要查看补点后实际用于回传的各尺度链，在 [coarse_to_fine](namp/regression.py) 的 `parent = None` 处查看 `[(g.exp.tolist(), c["layers"]) for g, c in passes]`。

### 在 PyCharm 里查看格内采样

在 [sampling.py](namp/sampling.py) 的 `bank` 中，找到 `batch = center + rng.uniform(-0.5, 0.5, size)`，再在 `for local in batch` 处暂停。此时每行代表一个起点。双罐任务的前两列是液位的细格坐标，第三列已恢复为原相位对应的坐标。两个液位的格长都是 0.3，所以物理采样范围是各自格点中心左右 0.15。

同一批起点分别试算不同动作。进入 `estimate` 查看 `prob`，后继格点的概率仍按出现频率计算。比如 4 个均匀起点中有 3 个到达同一目标，其转移概率就是 0.75。样本不足时扩容会保留旧样本。

### 顺着函数调用读一轮

1. [fine.build](namp/fine.py) 从根点按到达概率补点。[sampling.estimate](namp/sampling.py) 将动作对应的后继样本汇成转移分布。连续动作拟合只负责提出新候选，拟合出的 0.8037810 也要重新采样评分。
2. [diffuse](namp/diffusion.py) 让概率从根点的 1 开始传播。同层抵达同一点的概率先相加，之前层已到达的点记为重复。正负锚点停止扩散，价值贡献分别按 +1、−1 计算。双罐只有失败锚点，安全撑到期限由场景判为成功。
3. [choose_direction](namp/search.py) 在每轮每次粗化前调用一次。[SparseChain](namp/attention.py) 用相对格点坐标和首达概率表示根点周围的非零项。C 给出粗化方向先验，PUCT 结合历史回报和访问次数选出候选。满足分数及相似度条件的方向才加权融合。最终方向确定后才构造粗图。
4. [Model.law_view](namp/graph.py) 为每个下层格点导出一条选中的运动规律。[Projection](namp/abstraction.py) 分别投影起点与终点。多个下层起点落入同一粗点时，各条规律分别成为可选抽象行为。普通粗层自循环记为停止质量，其他概率保持原值。缺少直接来源时可插值，邻点的终止事件不会复制为本点锚点。
5. [frontier.find_additions](namp/frontier.py) 把粗层边界请求追溯到细层，返回预算内可补充的样本。[coarse_to_fine](namp/regression.py) 先固定本轮各尺度前向链，再从最粗到最细逐级回传。各尺度内沿链逆序更新，全部完成才算一轮。

### 对着代码看一条价值公式

在 [Model.scores](namp/graph.py) 里，先看 `self.D @ values + self.b`，再看 `_add_outside`。对格点 $i$ 的一个有效动作 $a$，三部分合起来是

$$
Q(i,a)=\sum_{j\in G}D_{iaj}V(j)+b_{ia}+\sum_{z\notin G}D_{iaz}V_{\mathrm{store}}(z).
$$

$G$ 是当前图。转移持续 $t$ 步、概率为 $p$ 时，折扣权重为 $p\gamma_{\rm layer}^t$。$b$ 包括正负锚点的折扣贡献并扣除成本。图外普通格点仍可查历史价值。此双罐示例查不到时暂按 0 计算。当前区域规划器在已提供锚点几何的场景中使用[最近正负锚点的衰减初值](namp/anchor_decay.py)。复核时用 `assigned` 区分未赋值与明确赋值为 0。

扩散通过 `plan_select` 使用 Q 加探索奖励。回传用 `best_action` 取最大 Q。首次写入直接保存，已有值按 `value_fusion_p` 融合。跨尺度的 `_inherit` 另用 `scale_decay` 衰减父点价值，并根据规律相似度和真实证据调节融合权重。

### 在 PyCharm 中看 C 网络怎样给方向打分

打开 [attention.py](namp/attention.py) 中的 `AttentionPriorC`。先在 [search.py](namp/search.py) 的 `prior = planner.C.prior(...)` 处暂停。用 F7 进入推理，或直接在下表所列位置设断点，再按 F9。

| 断点 | 看什么 |
|---|---|
| `features, matrix, bins = adaptive_input(...)` | `local.entries` 是固定窗口内的首达点。`features.entries` 是完整链中的首达点。两者都不包含附加行 |
| `z = self.embed(self._features(matrix))` | 每个概率行有 d 个相对坐标和一列概率。末列为 −1 的附加行描述格长指数，−2 描述场景特征。双罐只加尺度行 |
| `scores, ranked = node.rank(...)` | `prior` 是结合旧树后的先验。`ranked` 包含入围方向的原下标 |
| `direction, target = top_blend(...)` | 同时满足高分和角度门槛才融合。`reference` 选择融合组之外排名最高的入围方向 |

观察范围至少覆盖整条已知首达链，存储量与非零点数有关。设原半径为 $r$，远处坐标 $|x|>r$ 在输入 C 之前变为 $\operatorname{sgn}(x)r[1+\log(|x|/r)]$。这一步保留概率与位移符号。若真实链仅有根点，仍只记录一个概率点，训练权重降为四分之一。

### PUCT 为什么能复用旧经验

[training.py](namp/training.py) 保留旧树中的所有节点，以原尺度与局部窗口为键，将不同候选列表内相同方向的旧 $W,N$ 分别求和。先验用 $P_i\propto P_{C,i}\exp(W_i^{旧}/(1+N_i^{旧}))$，无记录时修正因子为 1。旧的全局正方向列表保留供回放。新版固定完整候选表，按当前尺度、固定窗口首达概率和可选的场景特征分箱区分新节点。

新节点只统计成对比较。$Q_i=W_i/N_i$，未访问时取 0。训练时按下式排序一次，取前 `search_budget` 个方向。评测令 $c=0$，同分时优先选择先验高的方向。

$$
U_i=Q_i+cP_i\frac{\sqrt{1+\sum_jN_j}}{1+N_i}.
$$

## 第三遍跟踪学习和存档

1. 在 [episode.py](namp/episode.py) 的 `_run_window` 查看 `sample`。窗口号轮换抽查步，并在全部轮次和层级中轮换抽查有独立备选的选择。若提前终止，抽查步最多到末个实际决策。执行真实动作前保存模拟副本。
2. 窗口关闭后进入 [feedback.py](namp/feedback.py) 的 `compare`。原分支走实际轨迹，对照只替换抽查步的一次方向。两边保留同样的搜索预算，替换后重新建粗链、回传和控制。到同一约定步数或各自终止时比较。无人机若窗口恰好在门前结束，两边都允许在副本上多看一步。
3. 双罐案例 435100 首个窗口抽查第 4 步第 3 轮第 2 级。原增量 `[0,0,1]` 与备选 `[1,0,0]` 均得到 0.396370，优势为 0。两个方向各增加一次访问，累计收益保持不变，C 不更新。旧指标 `branch_reward` 为 0.134585，仅供比较。
4. 跟进 [attention.py](namp/attention.py) 的 `compare`。设 $m$ 为原方向与备选的 logit 差，损失为 $w|A|\operatorname{softplus}(-\operatorname{sgn}(A)m)$。若平局则跳过梯度更新。一个窗口最多训练 C 一次。进到 `training_session` 的 `commit` 可检查追加的成对统计，下一案例直接读回这些统计及 C 权重。

## 换一个应用时改哪里

从 [一维 Line 示例](tests/test_refactor.py) 开始。继承 [Environment](namp/environment.py)，提供代表动作矩阵 `actions`、步数上限 `limit` 以及 `initial`、`transition`、`event`、`score`。试算用的 `transition` 必须保持当前真实状态不变。任务如何判定到期成功、选哪份存档，放到场景入口，参考 [run_case](scenarios/run.py)。

若目标或动力学可变，在 `training_identity()` 中提供区分任务的可序列化参数。旧自定义任务接续 R131 存档时，须返回原有的 `env`、`goal`、`nuisance`、`geometry` 和 `exit_horizon` 字段及原值，参考 `Pump.training_identity`。已有储罐任务已处理。只有全新任务首次创建独立存档时才使用 `initialize=True`。

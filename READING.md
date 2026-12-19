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

先区分三个量。**V** 是格点已有的价值，**Q** 是在该格点采用某个动作的估计价值，**branch_reward** 是实际走完一段轨迹后才得到的反馈。

| 完整迭代 | 调用方向搜索 | 细、中、粗图节点数 | 根格点 V 的变化 |
|---|---|---|---|
| 1 | 是 | 6、6、6 | 0 → −0.222404 |
| 2 | 否 | 2、2、2 | −0.222404 → −0.221847 |
| 3 | 否 | 5、5、5 | −0.221847 → −0.225961 |

调试时在 `regression.coarse_to_fine(self, levels)` 处暂停三次。每次比较 `path`、`graph.points` 和 `graph.store`。本步初始格长为 `(0.3, 0.3, 0.25)`。粗化指数依次为 `(0,1,1)` 和 `(0,2,2)`，各维格长为初始格长乘以 2 的对应次幂。

**固定的是尺度序列。** `attach_values` 按尺度指数找到价值表，再用整数格点坐标查值。后两轮在同一套坐标上用最新价值重新建链。节点、动作和扩散路径可以变化，也可以完全相同。下一次真实行动会重新搜索尺度。

### 逐级跟踪两次粗化

在 [Planner.plan](namp/planner.py) 的 `credit = search.choose_direction(self, graph, chain)` 处设断点。案例 435100 的第一次真实决策中，这个断点只在 `iteration == 0` 命中两次。每次先看 `graph.exp` 和 `chain["layers"]`，再按 F8 查看 `credit.direction`。

| 内层循环 | 送入 C 的链 | 本次指数增量 | 建图使用的累计指数 |
|---|---|---|---|
| `level == 0` | 细链，指数为 (0,0,0) | (0,1,1) | (0,1,1) |
| `level == 1` | 第一次粗化得到的链，指数为 (0,1,1) | (0,1,1) | (0,2,2) |

在 `chain = diffuse(self, coarse)` 处再设一个断点，按 F8 查看新链。三轮迭代各粗化两次，这一行共执行六次。若粗层发现需要补充的细格点，`for scale in path` 会在补点后依次重建粗图，沿用刚才的累计指数。最后在 `regression.coarse_to_fine` 里查看参与回传的链。

### 查看每一层的概率

在 [Planner.plan](namp/planner.py) 的 `active, finest, fine_chain = fine.build(self, root)` 处按 F8，按 Alt + F8 查看 `fine_chain["layers"]`。案例 435100 第一次真实决策的第一轮完整迭代得到以下结果。列表下标表示扩散深度，字典把图内节点编号映射到首达概率。

```python
[{0: 1.0}, {1: 1.0}, {2: 0.5}, {3: 0.4375}, {4: 0.4375}, {5: 0.4375}]
```

想看格点坐标时，可在同一个断点执行下列表达式。

```python
[{finest.points[i]: p for i, p in layer.items()} for layer in fine_chain["layers"]]
```

本例根格点为 `(2, 1, 20)`。最终有 0.5625 的概率质量命中失败锚点，0.4375 因重复到达而停止。每一层只存该层仍在传播的概率，停止的质量累计在 `events` 中。不同层不能直接相加当作一次概率分布。

| 变量 | 用途 |
|---|---|
| `chain.mass` | 在 [fine.build](namp/fine.py) 循环里查看这一层待展开的节点和概率 |
| `chain.layers` | 在 [ForwardChain.advance](namp/diffusion.py) 中，先保存本层字典，再为下一层生成新字典 |
| `fine_chain["layers"]` | 包含根层和所有非空到达层。若达到深度上限，还有一层已到达但尚未展开的节点 |
| `fine_chain["paths"]` | 只列出实际展开的节点编号。回传逆序遍历这些层，避免额外更新尚未展开的末层 |
| `fine_chain["arrivals"]` | 汇集各格点的首达概率，供 C 网络截取根点附近的稀疏窗口 |

新格点按预算分配编号，概率相同时按原先入图的来源顺序决定。正式链按转移的遍历顺序保存，保证同层回传顺序不变。最终拟合替换了已展开的转移行，或原先未纳入的目标后来入图时，按最终细图重新扩散。`fine_chain_reuses` 统计直接采用建图结果的次数，`fine_chain_rebuilds` 统计按最终细图重新扩散的次数。粗层后续若请求补点，会生成新图，原图的缓存对新图无效。要查看补点后实际用于回传的各尺度链，在 [coarse_to_fine](namp/regression.py) 的 `counts = policy.observed_counts(...)` 处查看 `[(g.exp.tolist(), c["layers"]) for g, c in passes]`。

### 在 PyCharm 里查看格内采样

在 [sampling.py](namp/sampling.py) 的 `bank` 中，找到 `batch = center + rng.uniform(-0.5, 0.5, size)`，再在 `for local in batch` 处暂停。此时每行代表一个起点。双罐任务的前两列是液位的细格坐标，第三列已恢复为原相位对应的坐标。两个液位的格长都是 0.3，所以物理采样范围是各自格点中心左右 0.15。

同一批起点分别试算不同动作。进入 `estimate` 查看 `prob`，后继格点的概率仍按出现频率计算。比如 4 个均匀起点中有 3 个到达同一目标，其转移概率就是 0.75。样本不足时扩容会保留旧样本。

### 顺着函数调用读一轮

1. [fine.build](namp/fine.py) 从根点按到达概率补点。[sampling.estimate](namp/sampling.py) 将动作对应的后继样本汇成转移分布。连续动作拟合只负责提出新候选，拟合出的 0.8035629 也要重新采样评分。
2. [diffuse](namp/diffusion.py) 让概率从根点的 1 开始传播。同层抵达同一点的概率先相加，之前层已到达的点记为重复。正负锚点停止扩散，价值贡献分别按 +1、−1 计算。双罐只有失败锚点，安全撑到期限由场景判为成功。
3. [choose_direction](namp/search.py) 在首轮每次粗化前调用一次。[SparseChain](namp/attention.py) 用相对格点坐标和首达概率表示根点周围的非零项。C 给出粗化方向先验，PUCT 结合历史回报和访问次数选出候选。满足分数及相似度条件的方向才加权融合。最终方向确定后才构造粗图。
4. [Model.law_view](namp/graph.py) 为每个下层格点导出一条选中的运动规律。[Projection](namp/abstraction.py) 分别投影起点与终点。多个下层起点落入同一粗点时，各条规律分别成为可选抽象行为。普通粗层自循环记为停止质量，其他概率保持原值。缺少直接来源时可插值，邻点的终止事件不会复制为本点锚点。
5. [frontier.find_additions](namp/frontier.py) 把粗层边界请求追溯到细层，返回预算内可补充的样本。[coarse_to_fine](namp/regression.py) 先固定本轮各尺度前向链，再从最粗到最细逐级回传。各尺度内沿链逆序更新，全部完成才算一轮。

### 对着代码看一条价值公式

在 [Model.scores](namp/graph.py) 里，先看 `self.D @ values + self.b`，再看 `_add_outside`。对格点 $i$ 的一个有效动作 $a$，三部分合起来是

$$
Q(i,a)=\sum_{j\in G}D_{iaj}V(j)+b_{ia}+\sum_{z\notin G}D_{iaz}V_{\mathrm{store}}(z).
$$

$G$ 是当前图。转移持续 $t$ 步、概率为 $p$ 时，折扣权重为 $p\gamma_{\rm layer}^t$。$b$ 包括正负锚点的折扣贡献并扣除成本。图外普通格点仍可查历史价值。查不到时数值暂按 0 计算，复核时用 `assigned` 区分未赋值和明确赋值为 0。

扩散通过 `plan_select` 使用 Q 加探索奖励。回传用 `best_action` 取最大 Q。首次写入直接保存，已有值按 `value_fusion_p` 融合。跨尺度的 `_inherit` 另用 `scale_decay` 衰减父点价值，并根据规律相似度和真实证据调节融合权重。

### 在 PyCharm 中看 C 网络怎样给方向打分

打开 [attention.py](namp/attention.py) 中的 `AttentionPriorC`。先在 [search.py](namp/search.py) 的 `prior = planner.C.prior(...)` 处暂停。用 F7 进入推理，或直接在下表所列位置设断点，再按 F9。

| 断点 | 看什么 |
|---|---|
| `z = self.embed(self._features(matrix))` | `matrix.shape` 为 `(m, d+1)`。m 是窗口内非零格点数，d 是空间维数。双罐每行有 3 个相对坐标和 1 个概率 |
| `context, _ = self.attention(...)` | `z.shape` 为 `(m, 24)`。同一个 z 提供查询、键和值的输入，4 个头各用 6 维 |
| `logits = self.out(encoded.mean(dim=0))` | 把 m 个格点沿第 0 维求平均。双罐输出 10 个固定槽位，`heads` 挑出当前可用方向 |
| `scores, ranked = node.rank(...)` | 执行前查看 `prior.tolist()` 和 `node.visits.tolist()`。按 F7 进入 PUCT，或按 F8 后查看 `ranked.tolist()` |

`forward` 输出未经归一化的分数。`prior` 关闭梯度追踪并对当前候选做 softmax。训练调用 `update`，直接把分数交给交叉熵函数。PyTorch 的 `train()` 现在只切换模块模式。

在 `(weight * loss).backward()` 暂停并按 F8，可以检查 `self.embed.weight.grad`。本次更新的权重来自窗口回报，符号会改变梯度方向。随后用 PyTorch 计算全网梯度范数。超过 5 时按比例缩小这次 SGD 的步长。旧实现记录损失时在概率上加了极小常数，极低概率下日志中的损失数值可能与当前稳定交叉熵不同。回放按参数变化和实际决策核对。

### 跟着案例 435100 读一次 PUCT

在 [search.py](namp/search.py) 的 `choose_direction` 里，`directions[i]` 是第 i 个方向，`heads[i]` 才是它对应的 C 输出槽。第一步第一次粗化时会看到以下数值。各列下标从 0 开始，表中分数保留四位小数。

| 候选下标 i | 方向增量 | 输出槽 | 先验 P | 最终分数 S |
|---:|---|---:|---:|---:|
| 0 | (0, 0, 1) | 2 | 0.1541 | 0.6045 |
| 1 | (0, 0, 2) | 7 | 0.1661 | 0.6517 |
| 2 | (0, 1, 1) | 4 | 0.2549 | 1.0000 |
| 3 | (0, 2, 2) | 9 | 0.2195 | 0.8609 |
| 4 | (1, 1, 1) | 3 | 0.2053 | 0.8054 |

**为什么已经恢复旧树，访问量却全为 0？** 树按尺度指数、稀疏首达概率和有序候选集共同查找。这一次遇到的是新上下文。其他节点的统计还在，C 也保留了之前学到的权重。

在 [puct.py](namp/puct.py) 的 `rank` 里跟踪两次排序。设 $N_i$ 和 $W_i$ 分别表示第 $i$ 个方向的累计访问量和累计回报。未访问时平均回报 $Q_i=0$，否则 $Q_i=W_i/N_i$。

$$
U_i=Q_i+1.4P_i\frac{\sqrt{1+\sum_j N_j}}{1+N_i},
\qquad
S_i=\frac{W_i+P_i/\max_j P_j}{1+N_i}.
$$

1. 按 $U_i$ 从大到小入围，最多保留 `search_budget` 个。本例 5 个全部入围。
2. 按 $S_i$ 对入围项重排。本例 `ranked.tolist()` 为 `[2, 3, 4, 1, 0]`。同分时沿用上一步顺序。
3. 回到 `top_blend`。前两名虽然平行，分差约为 0.139，超过 `fuse_gap=0.05`。最终采用 (0, 1, 1)，第二、三维格长各翻倍，访问分配为 `[0, 0, 1, 0, 0]`。
4. 此时 `Credit` 只记录选择。到 `settle` 才用真实窗口回报更新 `node.visits` 和 `node.returns`。可以在 `node.update(target, reward)` 前后比较两条向量。不要在调试器的监视表达式中调用更新方法，否则会重复记账。

若多个方向融合后取整恰好等于入围方向，则它独占一次访问。只有产生新方向时才按权重分摊。比如两方向各分到 0.5 次访问、窗口回报为 −0.4，各自的累计回报就减少 0.2。

## 第三遍跟踪学习和存档

回到 `_run_window`，在 `settle(planner, pending, reward)` 暂停。第一窗口已走 4 步，累计 8 条方向记录，窗口回报约 0.157524。每步执行后都更新真实转移证据。只有窗口满、任务终止或达到期限才统一结算 PUCT 和 C。随后 [training_session](namp/training.py) 保存训练状态。单次任务的格点价值留在本次规划器中，下一案例从存档继承 C、PUCT 和成功方向历史。

## 换一个应用时改哪里

从 [一维 Line 示例](tests/test_refactor.py) 开始。继承 [Environment](namp/environment.py)，提供代表动作矩阵 `actions`、步数上限 `limit` 以及 `initial`、`transition`、`event`、`score`。试算用的 `transition` 必须保持当前真实状态不变。任务如何判定到期成功、选哪份存档，放到场景入口，参考 [run_case](scenarios/run.py)。

若目标或动力学可变，在 `training_identity()` 中提供区分任务的可序列化参数。旧自定义任务接续 R131 存档时，须返回原有的 `env`、`goal`、`nuisance`、`geometry` 和 `exit_horizon` 字段及原值，参考 `Pump.training_identity`。已有储罐任务已处理。只有全新任务首次创建独立存档时才使用 `initialize=True`。

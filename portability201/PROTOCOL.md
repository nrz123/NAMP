# R201 实验口径与复现

[主报告](README.md) · [停止与训练](../experiments/flight201.py) · [闭环](../experiments/flight201_run.py) · [同状态重算](../experiments/flight201_same.py) · [指令替换](../experiments/flight201_actions.py) · [统计](../benchmarks/flight201.py)

## 控制条件

沿用 [Flight197](../scenarios/flight197.py) 的 12 维六自由度 MuJoCo 飞行器，控制步 0.15 秒，最多 16 步，初速沿目标方向有 1.6 米每秒的基础分量。目标中心距起点 1.2、2.4、3.6 米，安全进入半径 0.45 米的球即成功。失稳或越界优先失败，超时为 0。仅有终点反馈，不要求悬停。使用真实动力学直接推演、原中心判定、最近 3 个规律外推，不加格内采样、粗层回补或中间奖励。

[R197 配置](../experiments/flight197.py) 每轮格点预算 8、上限 10、深度上限 12、最多 4 层、完整价值迭代 3 轮，根节点可追加 1 轮。保留 PUCT 预算 5、探索系数 0.1、区域融合参数 0.5、17 个代表动作和高分动作加权融合。每次规划最多 4,000 次动力学调用和 1.5 秒进程 CPU 时间。首步计入 57 次冷启动查询和初始化耗时。实际执行环境推进、权重恢复、复制、记录落盘与离线复核分别处理。控制器计时包含链路观测开销。统一的是上限，未强制补齐剩余预算。

### 正锚点计数

每一轮完整价值迭代从空集开始。细链建好后，在调用 C 和 PUCT 选择下一级方向前，将本层前向链的正锚点加入集合。每建好一个新尺度，若仍能继续扩张，按相同规则检查。数量达到 K 即停止本轮后续粗化。已有层仍从粗到细完整回传，已有区域值继续继承。下一轮重建细链，重新计数。达到三次粗化上限后结束不记为提前停止。

- 物理成功事件按最细格坐标识别，区域命中以格点中心换算到同一套最细格坐标，同坐标跨来源和跨层均只计一次。不同坐标可能属于同一个终点球，不能解读为独立目标或独立证据。
- 保留正的投影根命中。负锚点仍吸收，但不增加正锚点计数。判断是否由粗层向前推演触达目标时，另行排除已经投影到目标的根。记录的是已选动作链上的命中，不遍历全部备选动作。
- fixed 使用 R200 默认逻辑，k1、k2、k3 只在实验进程中拦截下一次选方向的请求。fine 将最大层数设为 1，单列为纯细层对照。停止后不产生虚构访问或反馈。核心模块、搜索评分、价值传播和执行检查没有改动。
- [counting.csv](counting.csv) 另外从已存细链计算整次决策的跨轮统计。一个决策只贡献一次是否满足某条件的记录。two_before_final 表示到倒数第二轮结束时已经出现至少两个不同坐标。该离线计算未影响任何一次行动。

## 学习、配对和指标

1. 用 [R200 A](../portability200/center/a/learned.json.gz) 与 [B](../portability200/center/b/learned.json.gz) 原中心存档，奇数和偶数种子分别对应 A 和 B。四个多尺度组各自独立续训 201001 至 201072，每流 36 回合，每档每流 12 回合。从原存档继承 C 权重和 PUCT 访问、回报统计，超参数相同。沿用 R198 的 apart 备选方向与共同风扰复测。优先比较首轮首次粗化，如该位置缺失则从实际可用方向中抽取。整次决策无方向时跳过。逐回合核对分支号、访问、更新、轨迹、反事实及重采样反馈。
2. 测试种子 201201 至 201264，各跑三档，同一任务所有策略使用同一初值、目标与风。先冻结原存档比较五组，再冻结各自续训后的存档测试四个多尺度组，名称加 trained_。纯细层不用方向网络，仅测一次。共 192 个配对场景、1,728 条飞行、15,287 次闭环决策。学习与评估种子分离，测试不写回。
3. [summary.csv](summary.csv) 记录每档、每训练流及起步分组。initial_hit 按各组完全相同的首次细链分组，fine_reached 按独立纯细层策略第一次决策的任一轮命中分组。extra 表示该决策细层均未命中且存在非根粗层命中。strict 进一步排除已评估细层物理成功候选、细格中心成功候选以及粗根直接命中。nodes 是每轮已建各层格点数之和，含不同尺度对应的重叠区域。
4. [paired.csv](paired.csv) 差值均为左组减右组。每个训练流内有放回抽取 32 个种子，保留其三档及全部策略配对，随机种子 201，重复 10,000 次，取 2.5% 和 97.5% 分位数。单次成本按抽到的决策总数作分母。单档列出配对不一致样本的双侧精确检验。多组比较属于探索性分析，未做多重校正，区间不含重新训练不同网络的方差。没有事先设定非劣界值。
5. 首个决策从相同初态独立重算，校验 Q、动作、触达和路径。每层沿最高概率分支回放，逐边执行一个实际控制步，要求投影与真实终止类别同时一致，首次不一致即截断。first_wind 为首轮所有已建层带风前缀最大值，last_wind 为末轮，best_wind 再对轮次取最大值。各层的最大值是事后诊断，不代表控制器知道未来风扰。图长和两种回放步数分别取最大值。
6. [matched.csv](matched.csv) 沿冻结原版轨迹按相同历史重算，轮换组别运行顺序。每个决策的指令最大分量差超过 10⁻⁶ 才计改变。每个状态的相同替代指令合并为一次试飞。复算产生该指令的规划以取得真实后继预测，保留原版规划后的区域值及后续策略，仅替换当前执行动作。共 611 个不同的状态与替代动作组合，后续 2,627 次规划。wins 表示单步替换后由未成功变为成功，losses 反之。各状态并不独立。未改变的指令按原版结果处理。该干预不能给出全局最优动作标签。

[主预算](budgets.csv) 区分训练、闭环测试和首步离线审计。[干预预算](matched_budgets.csv) 单列同状态重算、原版重放、替代指令复算及后续决策。所有计时规划逐次检查预算。图路径回放和成败复核的离线物理积分不参与控制器选动作。原始存档按种子命名，另有 same_ 和 actions_ 两类配对记录。

## 复现

在仓库根目录运行，建议 Linux、Python 3.12 与 CPU 模式。检查已有存档可用下列命令。不要以 Python 优化模式关闭断言。

```bash
python -m pip install -r requirements-replay.txt mujoco==3.3.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m unittest discover -s tests -v
python -m benchmarks.flight201
python -m benchmarks.flight201_counts
```

如需重新训练和计时，请用独立空目录。下面的命令读取 R200 存档，所有新结果写入临时目录。不同机器的 CPU 结果会变化，较慢的机器可调低并发数。

```bash
out=$(mktemp -d)
raw="$out/raw"
python -m experiments.flight201 "$out" --workers 8
python -m experiments.flight201_run "$raw" --root "$out" --workers 8
python -m benchmarks.flight201 --root "$out" --stage "$raw" --pack-only
python -m experiments.flight201_same "$out" --root "$out" --workers 8
python -m experiments.flight201_actions "$out" --root "$out" --workers 8
python -m benchmarks.flight201 --root "$out" --stage "$raw"
python -m benchmarks.flight201_counts --root "$out" --write
python -m benchmarks.flight201 --root "$out"
python -m benchmarks.flight201_counts --root "$out"
```

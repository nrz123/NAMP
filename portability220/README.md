# R220　预设平移不变维度，复用动力学转移

在当前无接触、均匀重力的飞行器环境中，位置变化不会改变同一姿态、速度、角速度和控制量对应的运动规律。R220 默认在首次进入粗层时开启 x、y、z 位置复用，单次决策结束后释放缓存。

## 怎样配置

在工程根目录运行。下例在执行前选定维度，示例调用验证单步规划。正式配对测试会另外恢复训练存档。

```python
from experiments.flight220 import make
from experiments.flight_training import Frozen

p = make(218203, "forward", arm="coarse", cls=Frozen)
p.boundary.env.begin()
decision = p.plan()
print(decision.action, p.metrics["translated_predictions"])
```

| 配置 | 预设的物理状态下标 | 生效时机 |
|---|---|---|
| `off` | 无 | R219.1 对照 |
| `xy` | 0、1 | 全程，仅在高度等其他分量也完全一致时命中 |
| `xyz` | 0、1、2 | 全程 |
| `coarse` | 0、1、2 | 本次决策第一次构造粗图起，包含后续价值迭代 |

也可以单独选择任意获准的维度，例如只复用 x 轴。

```python
from experiments.flight219 import make
from experiments.flight_training import Frozen

p = make(218203, "forward", cls=Frozen,
         translation_axes=(0,), translation_scope="coarse")
```

在其他直接动力学场景中，先在环境类定义 `translation_axes`，声明确实满足条件的物理状态下标。默认空元组表示无声明。然后在创建递归规划器时调用 `use_recursive_actions(p, translation_axes=(0, 1), translation_scope="all")`。配置必须是声明集合的子集。场景变更为受位置相关的风、接触、阻力或碰撞响应影响时，应缩减或清空声明。高度边界仅判定终止时可以共享高度方向运动。若发生碰撞后改变速度或截断位置，则需重新验证。

## 复用的数学条件

记允许平移的物理维度为 $I$。给定控制 $u$，对仅在 $I$ 上非零的位移 $d$，场景须满足

$$
F(s+d,u) = F(s,u) + d.
$$

[动力学缓存](../namp/dynamics.py) 以其余连续状态分量的原始字节和完整控制量为键。姿态或速度只差很小也不合并。每个动作单独查询，缺失动作仍通过原计量接口批量试算。真实执行、实际风扰、可选 B 网络均不使用该缓存。

[飞行器](../scenarios/hover180.py) 记录 MuJoCo 六个积分子步的位移，按原次序逐个加在新位置上，避免合并位移造成格界附近的舍入差异。其他环境默认用单步位移，多次浮点累加的环境可以重写 `predict_translations` 返回有序位移。用户对新任务的声明仍需用实际动力学验证。

在新位置重新登记物理后继，重新量化和判定正负锚点、越界、奖励、自循环和区域价值。每个子格重新计算 $Q$ 与 Softmax，保留 R219.1 的直接子格划分和外推递归。相同的运动到不同位置可以获得不同的行为概率。C 网络与 PUCT 仍按当前局面选择粗化方向。

## 数值核验与强制三层粗化

[重复计时](replay.json) 使用 32 组随机状态、每组 17 个控制，544 个平移结果与独立的 MuJoCo 计算逐字节相同。另在 218208 正向场景固定 x 轴连续翻倍，检查完整的建图和一次粗到细回传。两边 2,789 个状态与控制组合的后继及 242 条递归综合规律一致。

| 累计动力学调用 | 关闭 | 按需复用 |
|---|---:|---:|
| 第一粗层 | 908 | 568 |
| 第二粗层 | 1,690 | 585 |
| 第三粗层 | 2,846 | 653 |

第三层累计减少 2,193 次调用（77.06%）。调用数含 57 次首次校准。先预热一组，随后交替执行 8 组，计时范围为建细图至回传完成，不含创建规划器和事后校验。CPU 中位数从 525.0 ms 降至 475.3 ms（降低 9.47%）。这是指定路径的机制检查，在线搜索不一定选择该路径。

## 自主规划配对检查

用 218203 和 218208 两个已有起点，各运行七种任务。每组与关闭复用单独配对，交换每步执行次序。复用并冻结 R218 A 的 a、b 两条 C 网络和 PUCT 存档，未继续训练。每次决策上限为 4,000 次动力学调用、1.5 CPU 秒，格点上限 20，允许 4 个额外外推格点。首次校准计入首步。每组的 197 个双方均完成的决策都核对了动作、价值迭代记录和实际执行后的完整状态，均一致。

| 按需复用对照 | 决策数 | 关闭调用 | 复用调用 | 调用减少 | 关闭 CPU 秒 | 复用 CPU 秒 |
|---|---:|---:|---:|---:|---:|---:|
| 只建细图 | 188 | 77,944 | 77,944 | 0 | 17.446 | 17.586 |
| 进入粗层 | 9 | 12,138 | 8,756 | 27.86% | 2.882 | 2.891 |
| 全部共同完成 | 197 | 90,082 | 86,700 | 3.75% | 20.328 | 20.478 |

这批起点的收益集中在进入粗层的 9 次决策。全程复用同样节省 3,382 次调用，但在其独立对照中 CPU 总时间增加 4.08%。按需复用增加 0.74%，配对每步耗时变化中位数为 −0.014 ms。计时受负载影响，现有闭环数据不能证明整体加速。

计入 1 次中断后，按需对照共有 198 次尝试。关闭时共调用 94,082 次、21.699 CPU 秒，复用时共调用 89,148 次、22.090 CPU 秒。218203 反向的第 8 次决策中，关闭时达到调用上限，复用时达到 CPU 上限。两种方式均在 14 场中成功 1 场、步数耗尽 9 场、越界 3 场、预算中断 1 场。两次配对使用相同场景，不能合并为独立样本，也不能据此推断成功率提高。

- 按需复用的[配对日志](coarse/pairs.jsonl)、[汇总](coarse/summary.json)、[三层检查](coarse/geometry.json)
- 全程复用的[配对日志](xyz/pairs.jsonl)、[汇总](xyz/summary.json)、[三层检查](xyz/geometry.json)

## 复现

建议使用 Linux 与 Python 3.12。独立压缩包内已包含 R218 A 两份完整存档。从 Git 增量导入时，按 R218 说明运行 `python -m benchmarks.flight218 --phase training --restore` 进行恢复。两条配对命令均要求使用新的输出目录。

```bash
python -m pip install -r requirements-replay.txt mujoco==3.3.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m unittest discover -s tests -p test_translation.py -v
python -m benchmarks.flight220_replay
python -m benchmarks.flight220 runs/r220-coarse --reuse coarse
python -m benchmarks.flight220 runs/r220-all --reuse xyz
```

单独启动后续训练可使用 `python -m experiments.flight220 runs/r220-train --arms coarse --workers 2`。该命令从两条旧存档分别续训并写到新目录，不会改动起始存档。

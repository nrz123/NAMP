# R222　分组马尔可夫概率推演

使用 R221 的 fresh/split 两条学习流分别初始化每组。每组 28 场续训，随后冻结，各测相同的 16 个新种子 × 7 个任务。12 维 MuJoCo、17 个代表行为、统一 Softmax 温度 0.06、完整区域价值回传、吸收锚点、递归划分、自循环剔除和粗层动力学复用均保留。每次决策最多 4000 次动力学采样、1.5 秒进程 CPU，细图从 8 格自适应至 20 格，深度上限 12，最多 3 层粗化，16 步内进入目标球计成功。预算中断计入分母。

[条件图](../namp/conditional.py) 将位置 X、线速度 V、姿态及角速度 R 编为共享顶点。先按同一行为分布在真实后继上累加概率，再按 X、(X,V)、(X,V,R) 的质量表示条件概率。保留稀疏的完整三元关联和联合区域值，直接传播联合分子。exact 保留每条关联。limited 另加近似，同一层同一 (X,V) 的待新增细格只让有来源且到达质量最高的一个 R 参与原有格点预算竞争。其余概率停止，保持原有回传规则。已知点、粗层直接划分和行为 Softmax 不施加此限制。没有将三组边缘概率独立相乘。

| 指标 | split | exact | limited |
|---|---:|---:|---:|
| 成功 / 112 | 24 | 23 | 22 |
| CPU 中断 | 13 | 14 | 2 |
| 进入粗层 / 粗层命中正锚点 | 42 / 22 | 40 / 20 | 97 / 34 |
| 总调用 | 742349 | 720047 | 952524 |
| CPU 秒 | 288.331 | 281.750 | 396.094 |
| 已执行决策首轮细格均值 | 18.47 | 18.49 | 7.53 |
| 已执行决策首轮细图 5% 概率深度 | 1.76 | 1.75 | 1.44 |

split 与 exact 在共同执行的 1371 步中控制、价值、概率图记录、路径与调用一致，CPU 增加 3.32%。limited 新增 11 场触达正锚点，均未成功。相对 split 的成功率变化为 −1.79 个百分点，按训练流分层对测试种子整组重采样 20000 次，95% 区间为 [−6.25, +2.68]。不将限分支设为默认。

## 复核与重跑

使用 Linux、Python 3.12、requirements-replay.txt 与 mujoco==3.3.7。将数据包解压到仓库同级 r222 目录。复核已有数据只运行环境设置和最后一行。重新试验请另建目录，仅复制 start/a 和 start/b 的 learned.json.gz 与 training.json.gz。进程计时会影响预算中断及学习样本。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export NAMP_R222=../r222
python -m experiments.flight222 "$NAMP_R222/training" --workers 6
python -m benchmarks.flight222_run "$NAMP_R222" --workers 7
python -m benchmarks.flight222_support "$NAMP_R222"
python -m benchmarks.flight222_verify "$NAMP_R222"
```

support.csv 独立重算同起点的首次细图，止于选择粗化方向前，只用于结构与概率诊断。按层将分组结果与原传播器核对。graph.csv 只统计已执行决策，首轮细图深度以根为第 0 步，按仍到达新格的总质量应用 1%、5%、10% 阈值。area 为非根各层质量之和。all_passes 是各轮各尺度的格点数之和，含重复构图。summary.csv 和 paired.csv 计入被中断尝试的开销。gains.csv 对每个指标只计基线未命中而变体命中的场次。

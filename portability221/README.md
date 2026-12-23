# R221　位置与线速度的分离计算

实验只改变无接触飞行器在进入粗层后的物理查询。执行控制仍调用原始 MuJoCo，规划保持 12 维联合格点、17 个代表行为、区域价值、完整粗细回传、锚点吸收、C 与 PUCT。保留 R220 的跨度门槛和 20 格上限。每步最多 4000 次动力学样本、1.5 秒进程 CPU，16 步一场。实际飞入半径 0.45 的目标球计成功。

| 指标 | off 原始 | coarse 仅位置 | split 位置和线速度 |
|---|---:|---:|---:|
| 成功 / 112 | 26 | 27 | 27 |
| 曾进入粗尺度的场次 | 37 | 37 | 37 |
| 含粗层的执行决策 | 118 | 118 | 123 |
| 粗层触达正锚点的场次 | 15 | 15 | 16 |
| 总调用 | 802613 | 746029 | 729733 |
| 总 CPU 秒 | 260.691 | 261.188 | 259.471 |
| CPU / 调用 / 计时中断 | 6 / 1 / 1 | 7 / 0 / 0 | 5 / 0 / 0 |

三个版本在各自与 split 共同完成的决策中给出相同控制、根策略、尺度路径和回传根价值。与 coarse 共有 1509 步，其中 118 步进入粗层，后者调用减少 12.41%，CPU 减少 3.82%。全程总 CPU 降幅只有 0.66%，按种子重采样的区间包含零。off 的一次计时读数为零，计为中断，不宜把差一场归因于决策质量。

## 限制与实现

[FlightMotion](../scenarios/flight221.py) 在同次决策内按旋转向量、角速度、完整有序控制批次缓存。若初速度相差 d，按六次子步各增加 dt·d 的位置变化，末速度补 d。接近格面、目标球或位置安全边界时重新调用相同的计量动力学。每个后继单独登记和判定。该关系依赖当前自由刚体模型，带阻力、接触、依赖速度的控制器需要重新验证。浮点结果不承诺按位相同。

## 复核

Python 3.12、requirements-replay.txt 和 mujoco==3.3.7。NAMP_R221 数据目录的 start/a 和 start/b 分别为 R220 完整测试的 training/coarse/a 和 training/coarse/b。每个目录保留 learned.json.gz 和 training.json.gz。完整日志和快照随独立实验数据包提供。以下命令从仓库根目录执行，核查原试验时直接运行最后三行。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export NAMP_R221=../r221
python -m benchmarks.flight221_motion
python -m experiments.flight221 "$NAMP_R221/training" --workers 6
python -m experiments.flight221_continue extended
python -m benchmarks.flight221_run "$NAMP_R221" --workers 7
python -m experiments.flight221_continue followup
python -m experiments.flight221_continue fresh
python -m benchmarks.flight221_verify "$NAMP_R221"
python -m benchmarks.flight221_steps "$NAMP_R221"
python -m benchmarks.flight221_costs "$NAMP_R221"
```

完整重跑请使用只含 start 的新目录。脚本保留已存在的场次和检查点。CPU 中断具有机器依赖性。初始续训与 extended 使用每组 44 个窗口，冻结后评测 221201 至 221216 各 7 个任务。独立续训 followup 和 fresh 共 24 个窗口只服务后续研究。split 两条流合计新增 4 次配对访问，回报差均为零，C 排序训练跳过并列样本，权重保持原值。fresh 有 14/16 个 split 窗口中断。后续快照未回填本次评测。

# SharedWM 训练、续训与回放

## 配置

| 文件 | 内容 |
|---|---|
| `conf/sharedwm/config.yaml` | World Model、Replay、BPTT、双策略和运行配置 |
| `conf/sharedwm/task/go2/base.yaml` | Go2 共用命令、控制和环境 |
| `conf/sharedwm/task/go2/rewards.yaml` | Go2 奖励权重、参数及 MuJoCo 和想象展开实现 |
| `conf/sharedwm/task/l1w/base.yaml` | L1-W 共用命令、控制和环境 |
| `conf/sharedwm/task/l1w/rewards.yaml` | L1-W 奖励权重、参数及 MuJoCo 和想象展开实现 |
| `conf/sharedwm/task/{go2,l1w}/{mujoco,mjwarp,motrix,mtxwarp}.yaml` | 仿真后端及其接触容量、域随机化配置 |

路径相对于 `src/legged_manipulation_unilab/`。使用 `uv run legged-train --task go2 --cfg` 打印最终配置。Go2 的 Raibert 权重由任务奖励配置指定。L1-W 的机身高度目标为 `0.30 m`，高度误差权重为 `-10`。

L1-W 步态频率为 1.5 Hz，任一指令超过阈值时启用步态，阈值为前进 1.0 m/s、横移 0.08 m/s、转向 0.2 rad/s。其余指令下相位归零，时钟输入为零，抬腿奖励关闭，接触奖励鼓励四轮支撑。

L1-W 的轮腿奖励参考本机 Uni-SuperMimic。支撑轮按
`(vx - yaw_rate * wheel_y) / wheel_radius` 跟踪轮速，使用归一化 Huber 奖励，
权重为 0.30，纯横移与零指令时关闭。传感器顺序为 FBL/FAR/RBL/RAR，
轮电机顺序为 FBL/FAR/RAR/RBL，支撑权重在计算轮速奖励前显式重排。
相位过渡宽度为 0.08，关节与轮子的动作变化率、加速度分别配置。
轮速静止惩罚仅在三维速度指令均不超过 0.01 时生效。

L1-W 使用加权奖励直接求和。机械臂 Planner 输出俯仰和横滚指令，底盘 Actor 在同一控制周期读取指令。末端目标在航向对齐坐标系中定义。
想象轮地接触使用 FK 高度的连续接触估计，滚动奖励额外乘支撑置信度，
防止极小接触概率获得接近满分的奖励。抬腿高度核仍沿用参考工程的
`target_foot_height=0.10`、`swing_reward_sigma=0.01`，贴地时奖励偏高的局限仍存在。

## 从零开始

```bash
bash train_sharedwm.sh --task go2 1024 30000

bash train_sharedwm.sh --task l1w 1024 30000
```

`CUDA_VISIBLE_DEVICES` 选择物理 GPU，CUDA 对进程可见的设备从 `cuda:0` 开始编号。两个数字依次是并行环境数和训练轮数，默认为 `1024 3000`。

CUDA 训练默认使用 BF16 MLP、Inductor 和 CUDA Graph，状态积分、FK、奖励和回报使用 FP32。CPU 训练默认使用 eager。BPTT 批量为 512，World Model 每轮更新 4 次，Replay 存在训练设备上。默认 `algo.utd=0.4`，每个环境按 2 步、3 步交替采样。设置 `algo.utd=null` 可切换为每轮固定采集 `algo.num_steps_per_env` 步。

DR 和随机动作延迟默认关闭。需要两者时，在命令末尾追加 `env.domain_rand.enabled=true env.domain_rand.randomize_action_delay=true`。

`training.cuda_graph=true` 启用 CUDA Graph，可与 Inductor 一起使用。它覆盖 WM、BPTT Actor 和 Critic。MJWarp 和 MtxWarp 的采集策略、动作、真实奖励和指令张量运算也支持图重放。MJWarp 训练默认启用固定形状的自动重置图，可追加 `env.autoreset_cuda_graph=false` 切回逐行重置。当速度课程或某个物理随机化重置项需要逐行执行时，会自动切回并打印原因。固定形状采样每步消耗随机数，同一种子在两种重置方式下的轨迹会有差异。TensorBoard 的 `Perf/cuda_graph_*_replays` 显示各段实际重放次数。CUDA 训练逐轮异步回读标量，保存检查点前会校验并写入该轮指标。

BPTT 会在每个更新内批量计算整段想象轨迹的 FK、奖励和 Critic 输入。评估稳态速度时，等待首次编译完成后再比较 `Perf/bptt_time` 与 `Perf/total_fps`。

## MJWarp

```bash
bash train_sharedwm.sh --task l1w --sim mjwarp 1024 30000
```

Go2 用 `--task go2`。训练脚本同步 MJWarp extra，日志位于 `logs/sharedwm-mjwarp/`。单独运行命令时用 `uv run --extra mjwarp`，训练脚本支持在位置参数前加 `--sim mjwarp`。`env.mjwarp_nconmax` 和 `env.mjwarp_njmax` 分别设置接触和约束容量。

MJWarp 训练和训练脚本默认使用项目里的 `logs/.tmp/` 存放临时文件。可用 `TMPDIR` 指定其他可写目录。

```bash
uv run --extra mjwarp sharedwm-play --run "${RUN}" --sim mjwarp --device cuda:0
uv run sharedwm-play --run "${RUN}" --sim mujoco --device cpu
```

两条命令都打开 MuJoCo 键盘窗口，`--sim` 决定实际推进机器人状态的物理后端。省略 `--sim` 时使用 checkpoint 记录的后端。

## MotrixSim 和 MtxWarp

```bash
# MotrixSim 用 CPU 跑物理，World Model 和策略在 GPU 上训练
bash train_sharedwm.sh --task go2 --sim motrix 512 30000

# MtxWarp 用 NVIDIA GPU 跑物理和学习
bash train_sharedwm.sh --task l1w --sim mtxwarp 512 30000
```

两个后端都支持 Go2 和 L1-W 的训练与续训。`--sim motrixsim` 是 `--sim motrix` 的别名。脚本同步同名依赖 extra，日志分别写到 `logs/sharedwm-motrix/` 和 `logs/sharedwm-mtxwarp/`。MtxWarp 需要 Linux x86-64 和 NVIDIA CUDA。

```bash
uv run --extra motrix sharedwm-play --run "${RUN}" --sim motrix --device cpu
uv run --extra mtxwarp sharedwm-play --run "${RUN}" --sim mtxwarp --device cuda:0
```

回放沿用 MuJoCo 键盘窗口，并关闭域随机化。训练时 MtxWarp 的足端接触力传感器使用求解器法向力，域随机化支持摩擦、PD 和任务层动作延迟，质量、质心、关节 armature 和外力推扰默认关闭。CPU Motrix 的 L1-W 保留配置中的 PD 增益，混合位置和轮电机模型的 PD 随机化默认关闭。

## 续训

将 `RUN` 设为已有运行目录，并沿用该次训练的任务、后端及配置覆盖项。以下命令从最新完整 checkpoint 恢复两个 Actor、两个 Critic、World Model、优化器及归一化统计，重新采集 Replay，在原日志目录追加 1000 轮。

```bash
bash train_sharedwm.sh --task l1w --sim mjwarp --resume "${RUN}" 2048 1000
```

日志默认写入 `logs/sharedwm-mujoco/Go2ArmManipLoco/` 或 `logs/sharedwm-mujoco/L1WArmManipLoco/`。一份训练目录包含完整 checkpoint、单独的 Actor 权重、实际运行配置和 TensorBoard 事件。

## 回放与 TensorBoard

```bash
uv run sharedwm-play --run "${RUN}" --device cpu
uv run legged-eval --run "${RUN}" training.device=cpu interactive.keyboard=true
uv run tensorboard --logdir logs/sharedwm-mujoco --host 127.0.0.1 --port 16006
```

回放入口支持包含两个 Actor 的完整 checkpoint、运行目录和任务日志目录。机器人和观测结构来自 checkpoint。L1-W 当前底盘观测为 64 维，包含四维门控步态时钟。旧的 60 维无相位权重可回放，恢复相位后训练需从头开始。

方向键控制前后与转向，`7/8` 横移，`Enter` 停车。`U/J`、`H/K`、`Y/O` 移动航向对齐系下的末端目标，`L` 回到初始末端目标。`Backspace` 手动重置，空格暂停。

TensorBoard 的 `WorldModel/loss` 是多步动力学监督误差，`Loss/leg_actor` 和 `Loss/arm_actor` 是负的想象回报。可并排查看 `Real/reward_leg`、`Real/reward_arm`、`Real/falls` 和实际 Pitch/Roll 误差。L1-W 额外记录 `WorldModel/final_wheel_velocity_rmse_rad_s`。

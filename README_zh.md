# 在 UniLab 上用共享可微世界模型学习全身移动操作

SharedWM 协调搭载 Airbot 机械臂的 Go2 四足机器人和 L1-W 轮足机器人的移动与操作，使其在全向移动的同时跟踪末端目标。共享可微世界模型支持**跨策略梯度传播**，使机械臂策略能根据末端跟踪效果，同时学习关节动作和发送给底盘的俯仰、横滚指令。训练支持 MuJoCo、MJWarp、MotrixSim 和 MtxWarp 四种物理后端。**单卡 RTX 5080，MJWarp 约 30 分钟完成 L1-W 的 20,000 轮训练。** [查看训练效率](#训练效率)


[English](README.md) · [训练与回放](migration/README.md) · [工程结构](docs/README.md)


## 演示

两台机器人在 MuJoCo 中执行相同的指令序列，展示前进、后退、左右横移和左右转向，同时跟踪机器人航向对齐坐标系下的连续末端轨迹。每段演示中，机械臂左右扫动，并三次向前下方伸展。橙点是末端目标，青点是测得的末端位置，蓝色箭头表示底盘平移指令，地面白点记录底盘的实际轨迹。

| Go2 + Airbot · 四足 | L1-W + Airbot · 轮足 |
| --- | --- |
| [![Go2 MuJoCo 演示](docs/media/go2-rollout.gif)](docs/media/go2-rollout.gif) | [![L1-W MuJoCo 演示](docs/media/l1w-rollout.gif)](docs/media/l1w-rollout.gif) |

演示分别使用两台机器人本地训练的 checkpoint，文件名均为 `model_34999.pt`。仓库提供演示 GIF。要运行回放，请使用本地已有的兼容权重，或按下文完成训练后使用生成的权重。

### 足臂协同扩大末端工作空间

两台机器人都演示了向前伸展、贴近地面横扫和抬臂收回。Go2 全程给定零底盘速度指令，原地调整机身姿态配合机械臂。L1-W 前 **2 秒**给定 **0.20 m/s** 的前进速度，后 **2 秒**保持前进并叠加 **+0.20 rad/s** 的左转角速度。每段 GIF 长 **4 秒**，画面显示实测的末端前伸距离和离地高度。

| Go2 + Airbot · 四足 | L1-W + Airbot · 轮足 |
| --- | --- |
| [![Go2 低位前伸](docs/media/go2-low-reach.gif)](docs/media/go2-low-reach.gif) | [![L1-W 低位前伸](docs/media/l1w-low-reach.gif)](docs/media/l1w-low-reach.gif) |
## SharedWM 的工作原理

- **全身控制。** 机械臂策略输出关节目标，并规划机身俯仰和横滚。底盘策略在同一控制步接收该规划和底盘速度指令，使机身在机械臂伸展时同步调整姿态。
- **可微世界模型。** 动力学模型从仿真轨迹中学习底盘和关节如何响应控制目标，用于联合展开两个策略，并沿预测轨迹计算移动与末端跟踪奖励。
- **时间反向传播（BPTT）。** 末端跟踪的梯度经过可微正向运动学、世界模型和底盘策略，传回机械臂策略的俯仰与横滚规划器。两个策略分别根据各自的回报更新自身参数。

L1-W 在腿和机械臂的关节位置目标之外增加四个轮速目标，并使用随速度指令启停的步态时钟。

## 仿真后端

Go2 和 L1-W 在四种后端上共用训练和回放接口。`--sim` 选择物理引擎。使用 CPU 物理后端时，世界模型和两个策略仍可在 GPU 上训练。

| 物理后端 | 物理仿真设备 | 训练参数 | uv 依赖 |
| --- | --- | --- | --- |
| MuJoCo | CPU | `--sim mujoco`（默认） | 基础安装 |
| MJWarp | NVIDIA GPU | `--sim mjwarp` | `--extra mjwarp` |
| MotrixSim | CPU | `--sim motrix` | `--extra motrix` |
| MtxWarp | NVIDIA GPU，Linux x86-64 | `--sim mtxwarp` | `--extra mtxwarp` |

训练脚本会自动选择对应依赖。直接使用 `uv run` 时，把 extra 写在命令名前。各后端的接触和域随机化配置见[训练指南](migration/README.md)。

## 训练效率

**单卡 RTX 5080 使用 MJWarp，30 分 38 秒完成 L1-W 的 20,000 轮训练。** 两个策略从随机权重开始，使用 2,048 个并行环境，全程平均 **10.9 轮/秒**，约 **55,700 个真实环境步/秒**。

![四种物理后端在 L1-W 训练中的端到端吞吐量](docs/media/backend-throughput.png)

| 后端 | 训练轮/秒 | 真实环境步/秒 |
| --- | ---: | ---: |
| MJWarp | 10.9 | 55,700 |
| MtxWarp | 10.9 | 55,600 |
| MotrixSim | 6.1 | 31,300 |
| MuJoCo | 4.3 | 22,100 |

MJWarp 一行取 20,000 轮完整训练的全程均值。其余三行取同一台 Ryzen 7 9700X + RTX 5080 上各 100 轮 L1-W 短测的稳态吞吐量，短测设置 `OMP_NUM_THREADS=1` 并关闭终端面板。四次训练均使用 2,048 个环境，每轮更新世界模型 4 次，BPTT 想象步数为 32、批量为 512，随机种子为 1，关闭域随机化和动作延迟。


- **GPU 采集。** MJWarp 和 MtxWarp 在 GPU 上执行策略推理、指令更新和奖励计算。任务配置允许时，MJWarp 也用 CUDA Graph 重放固定形状的环境重置。
- **策略与世界模型更新。** MLP 使用 BF16、编译和 CUDA Graph 减少内核启动开销。运动学、奖励和回报使用 FP32。BPTT 将想象轨迹上的运动学和奖励计算合并为批量运算。
- **数据传输。** 经验回放保存在学习设备上，训练指标异步回读。

## 快速开始

在 Linux 上准备好 [uv](https://docs.astral.sh/uv/) 和 Python 3.11–3.13 后，在仓库根目录按所用后端任选一条安装命令。MuJoCo 包含在基础依赖中，其他后端通过 `--extra` 安装。

```bash
uv sync                  # MuJoCo（CPU，默认）
uv sync --extra mjwarp   # MJWarp（NVIDIA GPU）
uv sync --extra motrix   # MotrixSim（CPU）
uv sync --extra mtxwarp  # MtxWarp（NVIDIA GPU）
```

安装后可检查资产和任务配置。以下以 Go2 和默认的 MuJoCo 后端为例。

```bash
uv run legged-assets
uv run legged-train --task go2 --cfg
```

资产命令会输出随项目提供的机器人模型缓存目录。配置检查会打印解析后的 Go2 参数并退出。用 `--task l1w` 可检查 L1-W 的配置。

## 训练

训练使用`--task `选择机器人资产       `--sim `选择物理后端，并行环境数和训练轮数可自行设定。
```bash
uv run legged-train --task go2 --sim mujoco algo.num_envs=1024 algo.max_iterations=30000
uv run --extra mjwarp legged-train --task l1w --sim mjwarp algo.num_envs=2048 algo.max_iterations=20000
```

仓库提供简化训练脚本，20k 示例的等价脚本命令为 `bash train_sharedwm.sh --task l1w --sim mjwarp 2048 20000`，两个数字依次为并行环境数和训练轮数。域随机化和随机动作延迟默认关闭。如需同时开启，在命令末尾追加 `env.domain_rand.enabled=true env.domain_rand.randomize_action_delay=true`。续训和 TensorBoard 用法见[训练指南](migration/README.md)。

## 评估与视频录制

完成上述 L1-W 训练后，在仓库根目录执行以下命令。回放默认取最新运行目录中编号最大的权重，在 MuJoCo 中进行评估。`RUN` 也可以直接指定某个运行目录或 `model_*.pt` 文件。

```bash
RUN=logs/sharedwm-mjwarp/L1WArmManipLoco
uv run sharedwm-play --run "$RUN" --sim mujoco --device cpu
```

↑/↓ 增减前进速度，←/→ 调整转向，`7`/`8` 横移，Enter 停车。`U`/`J`、`H`/`K`、`Y`/`O` 分别沿 x、y、z 轴增量调整末端目标。加 `--no-keyboard` 可改用任务自动采样指令，也可直接运行 `uv run legged-eval --run "$RUN" --sim mujoco training.device=cpu`。评估上述 Go2 训练时，设置 `RUN=logs/sharedwm-mujoco/Go2ArmManipLoco`。

以下命令把 10 秒自动采样指令的回放录制为 MP4。在 Linux 上通过 EGL 离屏渲染，视频编码器由 uv 按需提供。

```bash
MUJOCO_GL=egl uv run --with imageio-ffmpeg sharedwm-play --run "$RUN" --sim mujoco --device cpu \
  --record videos/rollout.mp4 --duration 10
```

## 修改任务或控制器

| 修改目标 | 文件位置 |
| --- | --- |
| 机器人指令、控制或奖励 | [Go2 任务配置](src/legged_manipulation_unilab/conf/sharedwm/task/go2/) · [L1-W 任务配置](src/legged_manipulation_unilab/conf/sharedwm/task/l1w/) |
| 世界模型、经验回放或策略训练参数 | [共用训练配置](src/legged_manipulation_unilab/conf/sharedwm/config.yaml) |
| 机器人模型、网格或场景 | [随项目提供的机器人资产](src/legged_manipulation_unilab/assets/robots/) |

许可证及来源见[项目许可证](LICENSE)和[来源与资产声明](NOTICE.md)。

## 参考仓库

- [UniLab](https://github.com/Motphys/UniLab)
- [SuperMimic](https://github.com/HybridRobotics/supermimic)
- [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)
- [RoboDuet](https://github.com/locomanip-duet/RoboDuet)
- [legged-manipulation_unilab](https://github.com/unilabsim/legged-manipulation_unilab)

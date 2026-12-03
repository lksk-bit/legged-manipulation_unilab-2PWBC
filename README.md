# Learning Whole-Body Loco-Manipulation with a Shared Differentiable World Model on UniLab

SharedWM coordinates locomotion and arm motion on the Go2 quadruped and the L1-W wheeled quadruped. Both robots use an Airbot arm to track end-effector targets while moving in any planar direction. Through **cross-policy gradient propagation** in a shared differentiable world model, the arm policy learns how to move its joints and what body pitch and roll to request from the locomotion policy. Training supports MuJoCo, MJWarp, MotrixSim and MtxWarp. **With MJWarp, one RTX 5080 completes 20,000 L1-W training iterations in about 30 minutes.** [See training efficiency](#training-efficiency)

[简体中文](README_zh.md) · [Training and playback](migration/README.md) · [Project layout](docs/README.md)

## Demonstrations

The same command sequence runs on both robots in MuJoCo. Each robot moves forward and backward, strafes in both directions, and turns left and right while tracking a continuous tool trajectory in the robot's heading-aligned frame. The arm sweeps side to side and makes three forward-and-down reaches during each run. The amber dot marks the target, the cyan dot marks the measured tool position, and the blue arrow shows the commanded planar motion. White floor dots trace the actual base path.

| Go2 + Airbot · Quadruped | L1-W + Airbot · Wheel-legged |
| --- | --- |
| [![Go2 MuJoCo rollout](docs/media/go2-rollout.gif)](docs/media/go2-rollout.gif) | [![L1-W MuJoCo rollout](docs/media/l1w-rollout.gif)](docs/media/l1w-rollout.gif) |

Both GIFs use the locally trained checkpoint `model_34999.pt` for their respective robots. The GIFs are included in this repository. To run playback yourself, use a compatible checkpoint from your own training run or an existing local copy.

### Leg–arm coordination expands the reachable workspace

Both robots reach forward, sweep close to the floor, and lift the tool back up. Go2 holds a zero base velocity command and adjusts its posture in place. L1-W is commanded to move forward at **0.20 m/s** for **2 s**, then adds a **+0.20 rad/s** left-turn command for **2 s** while keeping the forward speed command. Each 4-second clip displays measured tool reach and height.

| Go2 + Airbot · Quadruped | L1-W + Airbot · Wheel-legged |
| --- | --- |
| [![Go2 low forward reach](docs/media/go2-low-reach.gif)](docs/media/go2-low-reach.gif) | [![L1-W low forward reach](docs/media/l1w-low-reach.gif)](docs/media/l1w-low-reach.gif) |

## How SharedWM works

- **Whole-body control.** The arm policy produces arm joint targets and plans body pitch and roll. The locomotion policy takes that plan in the same control step, alongside the commanded base velocity, so the base can adjust its posture as the arm reaches.
- **Differentiable world model.** A learned dynamics model fits trajectories from the physics backend and predicts how the base and joints respond to control targets. It rolls the two policies forward together and evaluates locomotion and end-effector tracking rewards along the predicted trajectory.
- **Backpropagation through time (BPTT).** End-effector tracking gradients flow through differentiable forward kinematics, the world model and the locomotion policy to the arm policy’s pitch/roll planner. Each policy updates its own parameters using its own return.

L1-W adds four wheel velocity targets to the leg and arm position targets and uses a command-gated gait clock.

## Simulation backends

Go2 and L1-W share the same training and playback interfaces across all four backends. `--sim` selects the physics engine. The world model and both policies can train on CUDA even when physics runs on the CPU.

| Physics backend | Physics device | Training flag | uv dependency |
| --- | --- | --- | --- |
| MuJoCo | CPU | `--sim mujoco` (default) | Base installation |
| MJWarp | NVIDIA GPU | `--sim mjwarp` | `--extra mjwarp` |
| MotrixSim | CPU | `--sim motrix` | `--extra motrix` |
| MtxWarp | NVIDIA GPU, Linux x86-64 | `--sim mtxwarp` | `--extra mtxwarp` |

The launcher selects the matching extra automatically. With `uv run`, pass the extra before the command. Backend-specific contact and domain randomization settings are documented in the [training guide](migration/README.md).

## Training efficiency

**One RTX 5080 trained L1-W for 20,000 iterations with MJWarp in 30 min 38 s.** Both policies started from random weights. With 2,048 parallel environments, the run averaged **10.9 iterations/s** and **55,700 real environment steps/s**.

![End-to-end L1-W training throughput across four physics backends](docs/media/backend-throughput.png)

| Backend | Training iterations/s | Real environment steps/s |
| --- | ---: | ---: |
| MJWarp | 10.9 | 55,700 |
| MtxWarp | 10.9 | 55,600 |
| MotrixSim | 6.1 | 31,300 |
| MuJoCo | 4.3 | 22,100 |

The MJWarp row reports the average over the full 20,000-iteration run. The other three rows report steady-state throughput from 100-iteration L1-W runs on the same Ryzen 7 9700X and RTX 5080, with `OMP_NUM_THREADS=1` and the terminal panel disabled. All four runs used 2,048 environments, four world-model updates per iteration, a 32-step BPTT horizon, a batch size of 512 and seed 1. Domain randomization and action delay were disabled.

- **GPU collection.** MJWarp and MtxWarp keep policy inference, commands and rewards on the GPU. MJWarp also replays fixed-shape resets with CUDA Graphs when supported by the task configuration.
- **Policy and world-model updates.** Compiled BF16 MLPs and CUDA Graphs reduce kernel launch overhead. Kinematics, rewards and returns use FP32. BPTT batches kinematics and reward evaluation across the imagined trajectory.
- **Data movement.** Replay stays on the learner device and training metrics are copied back asynchronously.

## Quick start

On Linux with [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13, run one install command from the repository root for your physics backend. MuJoCo is included in the base dependencies. Use `--extra` to install another backend.

```bash
uv sync                  # MuJoCo (CPU, default)
uv sync --extra mjwarp   # MJWarp (NVIDIA GPU)
uv sync --extra motrix   # MotrixSim (CPU)
uv sync --extra mtxwarp  # MtxWarp (NVIDIA GPU)
```

Then check the assets and task configuration. This example uses Go2 with the default MuJoCo backend.

```bash
uv run legged-assets
uv run legged-train --task go2 --cfg
```

The asset command prints the cache directory for the bundled robot models. The config check prints the resolved Go2 settings and exits. Use `--task l1w` to check the L1-W configuration.

## Training

Use `--task` to select the robot and `--sim` to select the physics backend. Set `algo.num_envs` to the number of parallel environments and `algo.max_iterations` to the number of training iterations.

```bash
uv run legged-train --task go2 --sim mujoco algo.num_envs=1024 algo.max_iterations=30000
uv run --extra mjwarp legged-train --task l1w --sim mjwarp algo.num_envs=2048 algo.max_iterations=20000
```

The equivalent launcher for the 20k run is `bash train_sharedwm.sh --task l1w --sim mjwarp 2048 20000`. The two numbers select the environment count and training iterations. Domain randomization and random action delay default to off. To enable both, append `env.domain_rand.enabled=true env.domain_rand.randomize_action_delay=true`. For resuming and TensorBoard, see the [training guide](migration/README.md).

## Evaluation and video recording

After training L1-W, run the following commands from the repository root to open the MuJoCo viewer. Playback selects the highest-numbered checkpoint in the latest run. You can also set `RUN` to a specific run directory or a `model_*.pt` file.

```bash
RUN=logs/sharedwm-mjwarp/L1WArmManipLoco
uv run sharedwm-play --run "$RUN" --sim mujoco --device cpu
```

Use ↑/↓ for forward/backward, ←/→ to turn, `7`/`8` to strafe and Enter to stop. `U`/`J`, `H`/`K` and `Y`/`O` nudge the tool target along x, y and z. Add `--no-keyboard` for sampled task commands or run `uv run legged-eval --run "$RUN" --sim mujoco training.device=cpu`. For the Go2 training example, use `RUN=logs/sharedwm-mujoco/Go2ArmManipLoco`.

Record 10 seconds of sampled commands to an MP4. The Linux command below uses EGL for offscreen rendering and adds the video encoder for this invocation.

```bash
MUJOCO_GL=egl uv run --with imageio-ffmpeg sharedwm-play --run "$RUN" --sim mujoco --device cpu \
  --record videos/rollout.mp4 --duration 10
```

## Change the task or controller

| To change | Start here |
| --- | --- |
| Robot commands, controls, or rewards | [Go2 task config](src/legged_manipulation_unilab/conf/sharedwm/task/go2/) · [L1-W task config](src/legged_manipulation_unilab/conf/sharedwm/task/l1w/) |
| World model, replay, or policy training settings | [Shared training config](src/legged_manipulation_unilab/conf/sharedwm/config.yaml) |
| Robot models, meshes, or scenes | [Bundled robot assets](src/legged_manipulation_unilab/assets/robots/) |

See the [project license](LICENSE) and [source and asset notices](NOTICE.md).

## Reference repositories

- [UniLab](https://github.com/Motphys/UniLab)
- [SuperMimic](https://github.com/HybridRobotics/supermimic)
- [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)
- [RoboDuet](https://github.com/locomanip-duet/RoboDuet)
- [legged-manipulation_unilab](https://github.com/unilabsim/legged-manipulation_unilab)

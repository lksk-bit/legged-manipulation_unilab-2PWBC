# 2PWBC · Whole-Body Control on UniLab

**2PWBC (2 Policy Whole-Body Control)** coordinates locomotion and manipulation for Go2 and L1-W robots equipped with Airbot arms. In MuJoCo, the robots track end-effector targets while moving in any planar direction. The locomotion and arm policies learn through a shared differentiable world model (WM) using backpropagation through time (BPTT).

[简体中文](README_zh.md) · [Training and playback](migration/README.md) · [Project layout](docs/README.md)

## demonstrations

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
| Max reach **63.6 cm**, min height **3.1 cm** | Max reach **63.0 cm**, min height **5.3 cm** |

Go2 uses the original demo’s checkpoint (`model_34999.pt` from the November 24 run). L1-W uses the `model_34999.pt` from the November 25 run.

## How 2PWBC works

- **Whole-body control.** The arm policy produces arm joint targets and plans body pitch and roll. The locomotion policy takes that plan in the same control step, alongside the commanded base velocity, so the base can adjust its posture as the arm reaches.
- **Differentiable world model.** A learned dynamics model fits MuJoCo trajectories and predicts how the base and joints respond to control targets. It rolls the two policies forward together and evaluates locomotion and end-effector tracking rewards along the predicted trajectory.
- **BPTT.** Gradients from the multi-step return flow backward through the predicted states and the policy coupling. This lets the arm policy learn how its body plan affects future locomotion and end-effector tracking.

## Quick start

From the repository root on Linux, with [uv](https://docs.astral.sh/uv/) and Python 3.11–3.13:

```bash
uv sync
uv run legged-assets
uv run legged-train --task go2 --cfg
```

The asset command prints the cache directory for the bundled robot models. The config check prints the resolved Go2 settings and exits. Use `--task l1w` to check the L1-W configuration.

If you already have a compatible checkpoint, set `RUN` to its file path or enclosing run directory and open the MuJoCo viewer:

```bash
uv run 2pwbc-play --run "${RUN}" --device cpu
```

When you pass a run directory, playback selects the highest-numbered `model_*.pt` by default. Pass a specific checkpoint file to select an exact iteration. Playback restores the robot configuration from the selected checkpoint. Use the up/down arrows for forward/backward, left/right arrows to turn, and `7`/`8` to strafe. `U`/`J`, `H`/`K`, and `Y`/`O` move the tool target along its three axes. Use `--no-keyboard` to run with sampled task commands.

## Training

Both actors start from random weights. The arm planner supplies pitch and roll commands to the locomotion actor from the first collection step. The two numbers select the environment count and the number of updates.

```bash
bash train_2pwbc.sh --task go2 1024 30000
bash train_2pwbc.sh --task l1w --sim mjwarp 2048 30000
```

Pass `--sim mjwarp` for NVIDIA GPU physics. The launcher installs the optional MJWarp dependencies and writes runs to `logs/2pwbc-mjwarp/`. For direct training or playback, use `uv run --extra mjwarp` with the corresponding command. See the [training guide](migration/README.md#mjwarp) for examples.

Both tasks also support `--sim motrix` for MotrixSim CPU physics and `--sim mtxwarp` for MotrixSim CUDA physics. [Training and playback commands](migration/README.md#motrixsim-和-mtxwarp)

Append these overrides to the training command.

- `env.domain_rand.enabled=true` enables domain randomization (default `false`).
- `env.domain_rand.randomize_action_delay=true` enables random action delay (default `false`; requires DR).

- **L1-W** adds four wheel velocity targets to the leg and arm position targets and uses a command-gated gait clock.

See the [training guide](migration/README.md) for resuming a run, checkpoint compatibility, and TensorBoard.

## Change the task or controller

| To change | Start here |
| --- | --- |
| Robot commands, controls, or rewards | [Go2 task config](src/legged_manipulation_unilab/conf/wbc2p/task/go2/) · [L1-W task config](src/legged_manipulation_unilab/conf/wbc2p/task/l1w/) |
| World model, replay, or policy training settings | [Shared training config](src/legged_manipulation_unilab/conf/wbc2p/config.yaml) |
| Robot models, meshes, or scenes | [Bundled robot assets](src/legged_manipulation_unilab/assets/robots/) |

See the [project license](LICENSE) and [source and asset notices](NOTICE.md).

## Reference repositories

- [UniLab](https://github.com/Motphys/UniLab)
- [SuperMimic](https://github.com/HybridRobotics/supermimic)
- [RoboDuet](https://github.com/locomanip-duet/RoboDuet)
- [legged-manipulation_unilab](https://github.com/unilabsim/legged-manipulation_unilab)

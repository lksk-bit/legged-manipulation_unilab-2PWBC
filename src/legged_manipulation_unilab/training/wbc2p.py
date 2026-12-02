"""Training and agent-only keyboard playback for 2PWBC."""

from __future__ import annotations

import json
import time
from collections import deque
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from omegaconf import OmegaConf, open_dict
from torch.utils.tensorboard import SummaryWriter
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.base.process_device import bind_backend_process_device

from legged_manipulation_unilab.algos.wbc2p.bridge import QUAT, TaskBridge
from legged_manipulation_unilab.algos.wbc2p.cuda_graph import CudaGraph
from legged_manipulation_unilab.algos.wbc2p.geometry import desired_up, inverse, rotate, unit
from legged_manipulation_unilab.algos.wbc2p.learner import Learner
from legged_manipulation_unilab.algos.wbc2p.model import DualPolicy, wheel_action_bounds
from legged_manipulation_unilab.algos.wbc2p.replay import Replay
from legged_manipulation_unilab.algos.wbc2p.task import Task
from legged_manipulation_unilab.sim_backends import CUDA_BACKENDS, canonical_backend
from legged_manipulation_unilab.tasks.go2_arm.manager_env import _command
from legged_manipulation_unilab.training.wm_panel import TrainingPanel

_ENV_STEP_TIMINGS = {
    "apply_action_ms": "Perf/env_apply_action_time",
    "step_core_ms": "Perf/env_step_core_time",
    "backend_physics_ms": "Perf/env_physics_time",
    "update_state_ms": "Perf/env_update_state_time",
}


def checkpoint_path(run, checkpoint=-1):
    from legged_manipulation_unilab.cli import _resolve_eval_run

    source = _resolve_eval_run(run)
    if source.is_file():
        return source
    if str(checkpoint) != "-1":
        name = f"model_{checkpoint}.pt" if str(checkpoint).isdigit() else str(checkpoint)
        return source / name
    models = [p for p in source.glob("model_*.pt") if p.stem[6:].isdigit()]
    return max(models, key=lambda p: int(p.stem[6:]))


def load_checkpoint(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("format") == "roboduet_wm_v1":
        cfg = data["config"]
        env = cfg["env"]
        if "roboduet_switch" in env:
            env["wbc_switch"] = env.pop("roboduet_switch")
        scene = env.get("scene", {})
        if Path(scene.get("model_file") or "").name == "scene_roboduet.xml":
            from legged_manipulation_unilab.assets import ASSETS_ROOT_PATH

            scene["model_file"] = str(ASSETS_ROOT_PATH / "robots/l1_w_arm/scene_2pwbc.xml")
        data["format"] = "wbc2p_v1"
    if data.get("format") != "wbc2p_v1":
        raise ValueError(f"{path} is not a 2PWBC checkpoint")
    # Retired reward settings remain in the configs embedded in older checkpoints.
    retired_parameters = {
        "L1WArmManipLoco": (
            "stand_still_relaxation",
            "stand_still_low_goal_ratio",
            "stand_still_low_goal_pitch_min_ratio",
            "stand_still_low_goal_height",
            "stand_still_nominal_goal_height",
            "stand_still_full_pitch",
        ),
        "Go2ArmManipLoco": (
            "leg_pose_center_ratio",
            "leg_pose_stand_tolerance",
            "leg_pose_move_tolerance",
            "leg_pose_full_motion_command",
        ),
    }
    parameters = data["config"]["env"].get("reward_parameters", {})
    for name in retired_parameters.get(data["config"]["training"]["task_name"], ()):
        parameters.pop(name, None)
    return data


def _save_atomic(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def save_checkpoint(run, iteration, learner, cfg):
    config = OmegaConf.to_container(cfg, resolve=True)
    _save_atomic(
        {
            "format": "wbc2p_v1",
            "iteration": iteration,
            "config": config,
            "modules": {k: v.state_dict() for k, v in learner.modules.items()},
            "optimizers": {k: v.state_dict() for k, v in learner.optimizers.items()},
        },
        run / f"model_{iteration}.pt",
    )
    for side in learner.names:
        _save_atomic(
            {
                "format": "wbc2p_actor_v1",
                "side": side,
                "iteration": iteration,
                "config": config,
                "default_joint_pos": learner.policy.defaults,
                "state_dict": learner.modules[f"{side}_actor"].state_dict(),
            },
            run / f"{side}_actor.pt",
        )


def _check_wheeled_policy_layout(checkpoint):
    if (
        checkpoint["config"]["training"]["task_name"] == "L1WArmManipLoco"
        and checkpoint["modules"]["leg_actor"]["normalizer.mean"].numel() not in (60, 64)
    ):
        raise ValueError(
            "Unsupported L1-W policy observation width."
        )


def resume(learner, checkpoint, cfg):
    saved = checkpoint["config"]
    if saved["training"]["task_name"] != cfg.training.task_name:
        raise ValueError("2PWBC checkpoint belongs to a different robot task")
    _check_wheeled_policy_layout(checkpoint)
    if checkpoint["modules"]["leg_actor"]["normalizer.mean"].numel() != learner.policy.leg_width:
        raise ValueError(
            "Checkpoint gait-phase observation width differs from the current task. "
            "Start Stage 1 from scratch with the current gait configuration."
        )
    saved_history = saved["policy"]["history_length"]
    if saved_history != learner.policy.history:
        raise ValueError(
            f"Checkpoint uses {saved_history} history frames, "
            f"but training is configured for {learner.policy.history}. "
            f"Set policy.history_length={saved_history} to resume."
        )
    source = saved["stage"]
    if cfg.stage == "stage1" and source == "stage2":
        raise ValueError("Cannot resume Stage-1 from Stage-2")
    for name, module in learner.modules.items():
        if name in checkpoint["modules"]:
            module.load_state_dict(checkpoint["modules"][name])
            opt = learner.optimizers[name]
            saved_opt = checkpoint["optimizers"][name]
            live_options = ("lr", "fused", "capturable", "foreach")
            groups = [
                {**saved_group, **{key: live_group[key] for key in live_options}}
                for saved_group, live_group in zip(saved_opt["param_groups"], opt.param_groups, strict=True)
            ]
            opt.load_state_dict({**saved_opt, "param_groups": groups})
            if not learner.cuda_graph:
                for state in opt.state.values():
                    if isinstance(state.get("step"), torch.Tensor):
                        state["step"] = state["step"].cpu()
        elif source == cfg.stage:
            raise ValueError(f"Checkpoint is missing {name}")
    return int(checkpoint["iteration"]) + 1


def _make_env(cfg, envs, *, collector_observations=False, device=None):
    from legged_manipulation_unilab.assets import ensure_assets

    sim = cfg.training.sim_backend
    if sim == "motrix":
        from importlib.util import find_spec

        if find_spec("motrixsim") is None:
            raise RuntimeError("MotrixSim dependencies are missing. Run uv sync --extra motrix.")
    if sim in CUDA_BACKENDS:
        if sim == "mjwarp":
            from unisim.backend.mjwarp.dependencies import mjwarp_dependencies_available

            if not mjwarp_dependencies_available():
                raise RuntimeError("MJWarp dependencies are missing. Run uv sync --extra mjwarp.")
        else:
            from unisim.backend.motrix_gpu.dependencies import (
                MotrixGpuDependencyError,
                load_motrix_gpu_dependencies,
            )

            try:
                load_motrix_gpu_dependencies()
            except MotrixGpuDependencyError as exc:
                raise RuntimeError(f"{exc} Use uv sync --extra mtxwarp.") from exc
        device = torch.device(device or "cuda")
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError(f"{sim} requires a CUDA training or playback device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
        bind_backend_process_device(sim, str(device))
    ensure_assets()
    override = EnvConfigAdapter(cfg, root_dir=Path.cwd()).build_task_env_cfg_override()
    if cfg.training.play_only and sim in {"motrix", "mtxwarp"}:
        # Playback uses the nominal model even if the checkpoint enabled DR
        # terms that the selected Motrix runtime cannot apply.
        override.setdefault("domain_rand", {})["enabled"] = False
    if cfg.training.task_name == "L1WArmManipLoco" and "reward_implementation" not in cfg:
        # Old L1-W checkpoints stored the shared Go2 class for every term.
        from legged_manipulation_unilab.tasks.l1_w_arm.rewards import L1WArmReward

        for term in override["rewards"].values():
            if isinstance(term, dict) and term.get("func") == (
                "legged_manipulation_unilab.tasks.go2_arm.manager_env.Go2ArmReward"
            ):
                term["func"] = f"{L1WArmReward.__module__}.{L1WArmReward.__name__}"
    if collector_observations:
        override["wm_collector_observations"] = True
    env = create_env(cfg, num_envs=envs, env_cfg_override=override)
    if collector_observations and cfg.training.get("cuda_graph", False) and env.device_task:
        env.configure_cuda_graphs()
    return env


class Collector:
    def __init__(self, learner, replay, env, bridge, cfg):
        self.learner, self.replay, self.cfg, self.env, self.bridge = (
            learner,
            replay,
            cfg,
            env,
            bridge,
        )
        self.device = learner.device
        self.device_resident = bridge.device_resident
        self.layout = bridge.layout
        self.history = learner.policy.zeros(env.num_envs)
        self.episode_lengths = deque(maxlen=100)
        self.noise_scale = torch.tensor(
            [cfg.replay.exploration_std] * self.layout.joint_count + [cfg.replay.planner_exploration_std] * 2,
            device=self.device,
        )
        self.state = None
        self.context = None
        self.policy_step = self._policy_step
        if learner.cuda_graph:
            self.policy_step = CudaGraph(self._policy_step, self.device)

    def _policy_step(self, q, dq, quat, previous, command, leg_history, arm_history):
        noise = torch.randn(
            (self.env.num_envs, self.layout.joint_count + 2), device=self.device
        ) * self.noise_scale
        return self.learner.policy(q, dq, quat, previous, command, (leg_history, arm_history), noise)

    def snapshot(self):
        bridge, env = self.bridge, self.env
        return {
            "state": self.state,
            "context": self.context,
            "controller": bridge.controller(),
            "command_state": bridge.command_state(),
            "elapsed": (
                env.episode_length_buf.float() if self.device_resident
                else env.episode_length_buf.cpu().numpy().astype(np.float32, copy=True)
            ),
        }

    def pack_transitions(self, records):
        """Upload the CPU fields together and keep policy-generated history on-device."""
        keys = tuple(records[0])
        if self.device_resident:
            fields = {
                key: torch.stack([
                    torch.as_tensor(row[key], dtype=torch.float32, device=self.device)
                    for row in records
                ])
                for key in keys
            }
            return fields, fields
        tensors = []
        for key in keys:
            arrays = np.stack([row[key] for row in records])
            tensors.append(arrays.reshape(*arrays.shape[:2], -1))
        packed = torch.from_numpy(np.concatenate(tensors, axis=-1, dtype=np.float32))
        widths = [a.shape[-1] for a in tensors]

        def unpack(data):
            return {
                key: field.squeeze(-1) if records[0][key].ndim == 1 else field
                for key, field in zip(keys, data.split(widths, dim=-1), strict=True)
            }

        learner_fields = unpack(packed.to(self.device))
        replay_fields = (
            learner_fields
            if self.replay.storage_device == torch.device(self.device)
            else unpack(packed)
        )
        return learner_fields, replay_fields

    @torch.no_grad()
    def collect(self, steps):
        rewards, plans, records, dones = [], [], [], []
        leg_frames, arm_frames = [], []
        completed_lengths = []
        reward_terms: list[list[torch.Tensor | float]] = []
        reward_names = ()
        step_time = reset_time = 0.0
        step_timings = {}
        bridge, learner, env = self.bridge, self.learner, self.env
        terminations = torch.zeros(2, device=env.device)
        if self.state is None:
            self.state, self.context = bridge.state(), bridge.context()
        n = self.layout.joint_count
        for _ in range(steps):
            record = self.snapshot()
            # Only the deployable inputs cross to the GPU during the step.
            inputs = (
                self.state[:, self.layout.q], self.state[:, self.layout.dq], self.state[:, QUAT],
                record["controller"][:, :n], bridge.current_command(),
            )
            if self.device_resident:
                q, dq, quat, previous, command = (
                    torch.as_tensor(value, device=self.device) for value in inputs
                )
            else:
                actor_input = np.concatenate(inputs, axis=-1)
                q, dq, quat, previous, command = torch.from_numpy(actor_input).to(self.device).split(
                    (n, n, 4, n, bridge.command_dim), dim=-1
                )
            actions, plan, raw_plan, self.history = self.policy_step(
                q, dq, quat, previous, command, *self.history,
            )
            if learner.cuda_graph:
                # Replay stores transitions until the end of collection; the
                # next graph launch overwrites its own output buffers.
                actions, plan = actions.clone(), plan.clone()
            if env.device_task:
                action = actions
                bridge.command.set_body_plan(plan, raw_plan)
            else:
                if self.device_resident:
                    action = actions
                    plan_np, raw_plan_np = np.split(torch.cat((plan, raw_plan), -1).cpu().numpy(), 2, -1)
                else:
                    action, plan_np, raw_plan_np = np.split(
                        torch.cat((actions, plan, raw_plan), -1).cpu().numpy(), [n, n + 2], axis=-1
                    )
                    action = np.ascontiguousarray(action)
                bridge.command.set_body_plan(plan_np, raw_plan_np)
            started = time.perf_counter()
            result = env.step(action)
            step_time += time.perf_counter() - started
            timing = result.info.get("timing", {})
            for key, metric in _ENV_STEP_TIMINGS.items():
                if key in timing:
                    step_timings[metric] = step_timings.get(metric, 0.0) + timing[key] / 1000.0

            # The next state is reused as the next observation unless a
            # terminal reset changes the physics.
            self.state = bridge.state()
            target = bridge.action._target
            record.update(
                next_state=self.state, target=target.clone() if self.device_resident else target.copy(),
                action=action,
            )
            records.append(record)
            plans.append(plan)
            leg_frame, arm_frame = (history[:, -1] for history in self.history)
            leg_frames.append(leg_frame.clone() if learner.cuda_graph else leg_frame)
            arm_frames.append(arm_frame.clone() if learner.cuda_graph else arm_frame)
            done = result.terminated | result.truncated
            dones.append(done)
            rewards.append(torch.as_tensor(result.info["wbc2p_reward"]).mean(dim=0))
            log = result.info["log"]
            if not reward_names:
                reward_names = tuple(
                    name for name in log if name.startswith("reward/") or name in (
                        "wbc2p/leg_penalty_factor", "wbc2p/leg_target_clip_fraction",
                    )
                )
            reward_terms.append([log[name] for name in reward_names])
            terminations += torch.stack((result.terminated.sum(), result.truncated.sum()))
            reset_ids = done.nonzero().flatten()
            if reset_ids.numel():
                completed_lengths.append(env.episode_length_buf.index_select(0, reset_ids))
                started = time.perf_counter()
                env.reset(reset_ids)
                reset_time += time.perf_counter() - started
                self.state, self.context = bridge.state(), bridge.context()
                keep = (~done).to(self.device)[:, None, None]
                self.history = tuple(h * keep for h in self.history)

        batch, replay_fields = self.pack_transitions(records)
        leg_frame, arm_frame = torch.stack(leg_frames), torch.stack(arm_frames)
        learner.world.update_normalizers(
            batch["state"], batch["target"], batch["context"], batch["next_state"]
        )
        learner.policy.leg.normalizer.update(leg_frame)
        if learner.policy.arm is not None:
            learner.policy.arm.normalizer.update(arm_frame)
        self.replay.append_many(
            torch.stack(dones),
            **replay_fields,
            stage=torch.full(
                (steps, env.num_envs),
                2 if learner.stage2 else 1,
                dtype=torch.int8,
                device=self.replay.storage_device,
            ),
            leg_frame=leg_frame,
            arm_frame=arm_frame,
        )
        quat = batch["next_state"][..., QUAT]
        up = rotate(inverse(quat), unit(quat, 2))
        goal_up = desired_up(torch.stack(plans))

        def tilt(vector):
            x, y, z = vector.unbind(-1)
            return torch.stack((torch.atan2(-x, torch.hypot(y, z)), torch.atan2(y, z)), -1)

        pitch_mae, roll_mae = (tilt(up) - tilt(goal_up)).abs().mean((0, 1)).rad2deg().tolist()
        leg, arm = torch.stack(rewards).mean(dim=0).tolist()
        falls, timeouts = terminations.tolist()
        metric_means = (
            torch.stack([torch.stack(row) for row in reward_terms]).mean(dim=0).tolist()
            if env.device_task else np.mean(reward_terms, axis=0).tolist()
        )
        stats = {
            "Real/reward_leg": leg,
            "Real/reward_arm": arm,
            "Real/falls": falls,
            "Real/timeouts": timeouts,
            "Perf/simulation_time": step_time + reset_time,
            "Real/pitch_mae_deg": pitch_mae,
            "Real/roll_mae_deg": roll_mae,
            "Perf/env_step_time": step_time,
            "Perf/env_reset_time": reset_time,
            **step_timings,
            **dict(zip(reward_names, metric_means, strict=True)),
        }
        if self.cfg.training.sim_backend == "mujoco":
            stats["Perf/mujoco_time"] = stats["Perf/simulation_time"]
        if learner.cuda_graph:
            stats["Perf/cuda_graph_collection_policy_replays"] = self.policy_step.replays
            if env.device_task:
                for name, graph in env.collection_cuda_graphs.items():
                    stats[f"Perf/cuda_graph_collection_{name}_replays"] = graph.replays
        if completed_lengths:
            self.episode_lengths.extend(torch.cat(completed_lengths).tolist())
        if self.episode_lengths:
            stats["Real/mean_episode_length"] = float(np.mean(self.episode_lengths))
        return stats


def resolve_training_device(cfg):
    """Select the learner device and materialize its optimization defaults."""
    devices = cfg.training.devices or []
    if len(devices) > 1 or (devices and cfg.training.device is not None):
        raise ValueError(
            "2PWBC uses one learner device. Choose training.device or one training.devices entry"
        )
    device = torch.device(
        f"cuda:{devices[0]}"
        if devices
        else cfg.training.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    for option in ("compile", "cuda_graph"):
        if cfg.training.get(option) is None:
            cfg.training[option] = device.type == "cuda"
    return device


def train(cfg):
    if cfg.stage not in ("stage1", "stage2"):
        raise ValueError("stage must be stage1 or stage2")
    if cfg.world_model.representation != "gencoord" or cfg.policy.plan_vel:
        raise ValueError("2PWBC supports gencoord and a pitch/roll-only planner")
    if cfg.env.control_config.arm_action_mode != "raw":
        raise ValueError("2PWBC requires the raw arm actuator interface")
    stage1 = cfg.stage == "stage1"
    if (
        cfg.env.arm_stage.freeze_arm_joints != stage1
        or cfg.env.arm_stage.disable_ee_goal_trajectory != stage1
        or not cfg.env.wbc_switch.world_model_control
        or not cfg.env.wbc_switch.use_unified_observation
        or cfg.env.wbc_switch.start_steps != 0
        or cfg.env.wbc_switch.duration_steps != 0
    ):
        raise ValueError(
            "Use stage=stage1 or stage=stage2 to select the control and reward contract"
        )
    if cfg.replay.storage_device not in ("learner", "cpu"):
        raise ValueError("replay.storage_device must be learner or cpu")
    if cfg.replay.capacity < cfg.world_model.prediction_window:
        raise ValueError("replay.capacity must cover the dynamics prediction window")
    if (
        min(
            cfg.policy.history_length,
            cfg.world_model.prediction_window,
            cfg.world_model.updates,
            cfg.bptt.horizon,
            cfg.bptt.critic_epochs,
            cfg.algo.max_iterations,
            cfg.algo.save_interval,
            cfg.algo.num_envs,
            cfg.algo.num_steps_per_env,
            cfg.world_model.batch_size,
            cfg.bptt.batch_size,
            cfg.bptt.termination_softness,
        )
        <= 0
    ):
        raise ValueError("History, windows, updates and intervals must be positive")
    steps_per_update = Fraction(cfg.algo.num_steps_per_env)
    utd = cfg.algo.get("utd")
    if utd is not None:
        if not 0 < utd <= 1:
            raise ValueError("algo.utd must be in (0, 1] to collect at least one step per update")
        steps_per_update = 1 / Fraction(str(utd))
    device = resolve_training_device(cfg)
    profile_iteration = cfg.training.get("profile_iteration", -1)
    if cfg.training.get("cuda_graph", False) and device.type != "cuda":
        raise ValueError("training.cuda_graph requires a CUDA learner")
    if not isinstance(profile_iteration, int) or not -1 <= profile_iteration < cfg.algo.max_iterations:
        raise ValueError("training.profile_iteration must be -1 or a zero-based iteration in this run")
    if profile_iteration >= 0 and device.type != "cuda":
        raise ValueError("training.profile_iteration requires a CUDA learner")
    torch.manual_seed(cfg.algo.seed)
    source = (
        None
        if str(cfg.algo.load_run) == "-1"
        else checkpoint_path(cfg.algo.load_run, cfg.algo.checkpoint)
    )
    run_label = "joint" if cfg.stage == "stage2" and source is None else cfg.stage
    run = (
        Path(cfg.training.log_dir)
        if cfg.training.log_dir
        else Path(cfg.training.log_root)
        / str(cfg.training.task_name)
        / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{time.time_ns() % 1000000000:09d}_{run_label}"
    )
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(run / ".training.lock", timeout=0):
        _train_run(cfg, run, source, device, steps_per_update)


def _train_run(cfg, run, source, device, steps_per_update):
    run_config = run / "run_config.json"
    continuing = run_config.exists()
    if continuing and (
        source is None or source.resolve() != checkpoint_path(run).resolve()
    ):
        raise ValueError(f"Continuing {run} requires its latest checkpoint")
    checkpoint_data = load_checkpoint(source, device) if source else None
    if continuing and checkpoint_data["config"]["stage"] != cfg.stage:
        raise ValueError(f"Continuing {run} requires the same training stage")
    if continuing:
        saved_backend = checkpoint_data["config"]["training"].get("sim_backend", "mujoco")
        if saved_backend != cfg.training.sim_backend:
            raise ValueError(f"Continuing {run} requires the same physics backend")
    env = _make_env(cfg, cfg.algo.num_envs, collector_observations=True, device=device)
    try:
        env.set_autoreset(False)
        env.reset(seed=cfg.algo.seed)
        bridge = TaskBridge(env)
        stage2 = cfg.stage == "stage2"
        task = Task(bridge, stage2, cfg.bptt.termination_softness).to(device)
        learner = Learner(task, bridge, cfg, device)
        start = resume(learner, checkpoint_data, cfg) if checkpoint_data is not None else 0
        del checkpoint_data
        storage = device if cfg.replay.storage_device == "learner" else "cpu"
        replay = Replay(cfg.replay.capacity, env.num_envs, device, cfg.algo.seed, storage)
        collector = Collector(learner, replay, env, bridge, cfg)
        if not continuing:
            run_config.write_text(
                json.dumps({"config": OmegaConf.to_container(cfg, resolve=True)}, indent=2)
            )
        precision = "BF16 MLP / FP32 state" if device.type == "cuda" else "FP32"
        sim = cfg.training.sim_backend
        print(f"2PWBC {cfg.stage} using {sim} on {device} ({precision}): {run.resolve()}", flush=True)
        if learner.cuda_graph:
            print("CUDA Graph enabled for collection and learner updates", flush=True)
        panel = TrainingPanel(
            cfg.stage,
            device,
            env.num_envs,
            cfg.algo.max_iterations,
            enabled=cfg.training.live_panel,
            sim=sim,
        )
        with SummaryWriter(str(run), purge_step=start if continuing else None) as writer, panel:
            remaining = max(cfg.replay.warmup_steps, cfg.world_model.prediction_window)
            while remaining:
                chunk = min(remaining, cfg.algo.num_steps_per_env)
                collector.collect(chunk)
                remaining -= chunk
            panel.start_updates(compiling=cfg.training.compile)
            stop = start + cfg.algo.max_iterations
            profile_iteration = cfg.training.get("profile_iteration", -1)
            for iteration in range(start, stop):
                # Take the difference in cumulative collection budgets. Using
                # the saved iteration preserves the alternating phase on resume.
                collect_steps = int((iteration + 1) * steps_per_update) - int(
                    iteration * steps_per_update
                )
                profile = iteration - start == profile_iteration
                nvtx = torch.cuda.nvtx.range if profile else lambda _: nullcontext()
                with torch.cuda.profiler.profile() if profile else nullcontext():
                    begin = time.perf_counter()
                    with nvtx("2PWBC/Collection"):
                        stats = collector.collect(collect_steps)
                    collected = time.perf_counter()
                    with nvtx("2PWBC/World model"):
                        for update in range(cfg.world_model.updates):
                            batch = replay.sample(
                                cfg.world_model.prediction_window, cfg.world_model.batch_size, policy=False
                            )
                            if batch is None:
                                raise RuntimeError(
                                    "No contiguous episode segment in replay for the WM window"
                                )
                            stats.update(learner.train_dynamics(
                                batch, diagnostics=update + 1 == cfg.world_model.updates,
                            ))
                        if learner.cuda_graph:
                            learner.check_gradients()
                        elif device.type == "cuda":
                            torch.cuda.synchronize(device)
                    wm_finished = time.perf_counter()
                    with nvtx("2PWBC/BPTT"):
                        starts = replay.sample(
                            1, cfg.bptt.batch_size, cfg.policy.history_length
                        )
                        stats.update(learner.train_policies(starts))
                        if learner.cuda_graph:
                            stats.update({
                                "Perf/cuda_graph_wm_replays": learner.wm_update.replays,
                                "Perf/cuda_graph_actor_replays": learner.actor_update.replays,
                                "Perf/cuda_graph_critic_replays": learner.critic_update.replays,
                            })
                        stats = {k: float(v) for k, v in stats.items()}
                    finished = time.perf_counter()
                stats.update(
                    {
                        "Perf/collection_steps_per_env": collect_steps,
                        "Perf/collection_time": collected - begin,
                        "Perf/learning_time": finished - collected,
                        "Perf/world_model_time": wm_finished - collected,
                        "Perf/bptt_time": finished - wm_finished,
                        "Perf/replay_and_collection_time": collected
                        - begin
                        - stats["Perf/simulation_time"],
                        "Perf/total_fps": env.num_envs * collect_steps / (finished - begin),
                    }
                )
                for key, value in stats.items():
                    writer.add_scalar(key, value, iteration)
                checkpoint = None
                if (iteration + 1) % cfg.algo.save_interval == 0 or iteration + 1 == stop:
                    save_checkpoint(run, iteration, learner, cfg)
                    checkpoint = run / f"model_{iteration}.pt"
                panel.update(iteration, stats, checkpoint)
    finally:
        env.close()


class PolicySession:
    """The keyboard viewer protocol, driven only by the two deployable actors."""

    def __init__(self, env, policy):
        self.env, self.policy = env, policy
        self.data = env.robot_state
        self.command = _command(env)
        self.device = policy.defaults.device
        self.step_count = 0
        self.history = policy.zeros(env.num_envs)

    def reset(self):
        self.env.reset()
        self.history = self.policy.zeros(self.env.num_envs)
        self.step_count = 0

    def advance(self, controls):
        if not controls.consume_step_permission():
            return False
        c = self.command
        commands = c.policy_command()
        inputs = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in (
                self.data.joint_pos,
                self.data.joint_vel,
                self.data.root_link_quat_w,
                self.env.action_manager.action,
                commands,
            )
        ]
        action, plan, raw_plan, self.history = self.policy(*inputs, self.history)
        c.set_body_plan(plan.cpu().numpy(), raw_plan.cpu().numpy())
        self.env.step(action.to(self.env.device))
        self.step_count += 1
        return True

    def physics_state(self):
        return self.env.get_physics_state_snapshot()


def play(path, device=None, speed=1.0, *, keyboard=True, sim=None):
    from legged_manipulation_unilab.training.keyboard_play import run_keyboard_viewer

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = load_checkpoint(path, "cpu")
    _check_wheeled_policy_layout(ckpt)
    cfg = OmegaConf.create(ckpt["config"])
    if sim is not None:
        cfg.training.sim_backend = canonical_backend(sim)
    if cfg.training.task_name == "L1WArmManipLoco":
        width = ckpt["modules"]["leg_actor"]["normalizer.mean"].numel()
        with open_dict(cfg):
            cfg.env.command_config.enable_gait_phase = width == 64
            if width == 64 and cfg.env.command_config.get("gait_frequency", 0) <= 0:
                cfg.env.command_config.gait_frequency = 1.5
    cfg.interactive.speed = speed
    cfg.training.play_only = True
    sim_device = device if device.type == "cuda" else None
    env = _make_env(cfg, 1, device=sim_device)
    try:
        defaults = torch.tensor(
            env.robot_state.default_joint_pos[0], dtype=torch.float32, device=device
        )
        policy = DualPolicy(
            defaults,
            cfg.policy.history_length,
            cfg.policy.hidden_dims,
            cfg.stage == "stage2",
            cfg.policy.planner_scale,
            env.cfg.control_config.clip_actions,
            wheel_bounds=wheel_action_bounds(env),
            has_gait_phase=env.command_manager.get_term("task").phase is not None,
            gait_thresholds=(
                (env.cfg.command_config.gait_x_threshold,
                 env.cfg.command_config.gait_lateral_threshold,
                 env.cfg.command_config.gait_yaw_threshold)
                if env.cfg.asset.wheel_joint_names else None
            ),
        ).to(device)
        policy.leg.load_state_dict(ckpt["modules"]["leg_actor"])
        if policy.arm is not None:
            policy.arm.load_state_dict(ckpt["modules"]["arm_actor"])
        run_keyboard_viewer(PolicySession(env, policy.eval()), cfg, keyboard=keyboard)
    finally:
        env.close()

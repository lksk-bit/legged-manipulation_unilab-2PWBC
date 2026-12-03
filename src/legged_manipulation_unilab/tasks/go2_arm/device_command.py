"""Device-resident command clocks for the MJWarp collector."""

import numpy as np
import torch
from unilab.managers.command_manager import CommandTerm

from legged_manipulation_unilab.algos.sharedwm.cuda_graph import CudaGraph
from legged_manipulation_unilab.algos.sharedwm.geometry import (
    heading,
    multiply,
    rotate,
    tool_angles,
    yaw_pose,
    yaw_quat,
)
from legged_manipulation_unilab.tasks.geometry import cartesian_to_spherical, spherical_to_cartesian
from legged_manipulation_unilab.tasks.go2_arm.command_sampling import CommandSampler, euler_quat
from legged_manipulation_unilab.tasks.go2_arm.manager_env import (
    Go2ArmManipLocoCommand,
    clip_ee_goal_cart,
)


def _masked_write(target, mask, value):
    if target.ndim == 2:
        mask = mask[:, None]
    target.copy_(torch.where(mask, value, target))


class DeviceCommand(Go2ArmManipLocoCommand):
    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._masked_autoreset = env.masked_autoreset
        for name in (
            "vel_command_b", "phase", "pitch_roll", "plan_raw", "previous_plan_raw", "feet_phase",
            "curr_ee_goal_cart", "curr_ee_goal_sphere", "curr_ee_goal_world", "ee_goal_quat_world",
            "ee_goal_orn_euler", "ee_goal_orn_quat", "_ee_start_sphere", "_ee_goal_sphere",
            "_arm_goal_timer", "_traj_steps", "_traj_total_steps", "_episode_tracking_sum",
            "_episode_steps", "_pending_ee_reset", "_tcp_offset", "_tcp_rotation",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, torch.from_numpy(value.copy()).to(env.device))

        self.sampler = CommandSampler(
            self._task_cfg, self._ctrl_dt, self._ee_underground_limit(), self._device, self._rng
        )
        self._default_quat = euler_quat(self.sampler.default_orientation)
        self._world_ref = self._tensor((0.0, 0.0, self.reference_height))
        self._held_steps = np.iinfo(np.int32).max // 4
        self._velocity_step = self._sample_velocity_masked
        self._clock_step = self._advance_clocks
        self._publish_step = self._publish_goals

    def configure_cuda_graphs(self):
        generator = (self._rng.generator,)
        self._velocity_step = CudaGraph(self._sample_velocity_masked, self._device, generators=generator)
        self._clock_step = CudaGraph(self._advance_clocks, self._device, generators=generator)
        self._publish_step = CudaGraph(self._publish_goals, self._device)
        return {
            "command_velocity": self._velocity_step,
            "command_clocks": self._clock_step,
            "command_publish": self._publish_step,
        }

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self._device)

    @property
    def command(self):
        return self.vel_command_b

    @property
    def body_command(self):
        return torch.cat((self.vel_command_b, self.pitch_roll), -1)

    def policy_command(self):
        return torch.cat(
            (self.vel_command_b, self.pitch_roll, self.feet_phase, self.curr_ee_goal_cart, self.goal_tool_angles()),
            -1,
        )

    def goal_tool_angles(self):
        return tool_angles(self.ee_goal_orn_quat)

    def set_body_plan(self, command, raw):
        self.previous_plan_raw.copy_(self.plan_raw)
        self.plan_raw.copy_(self._tensor(raw))
        self.pitch_roll.copy_(self._tensor(command))

    def set_velocity_command(self, command):
        low, high = self.sampler.velocity_bounds.unbind()
        self.vel_command_b.copy_(self._tensor(command).reshape(3).clamp(low, high))

    def enable_ee_hold(self):
        self._hold_ee_command = True
        self.ee_goal_orn_euler.copy_(self.sampler.default_orientation)
        self.ee_goal_orn_quat.copy_(self._default_quat)

    def _write_ee_goal_cart(self, cart):
        # Optional fixed goal set from the host, outside the collector.
        cfg = self._task_cfg.goal_ee
        point = clip_ee_goal_cart(np.asarray(cart, dtype=np.float32), cfg)
        if ((point < cfg.collision_upper_limits) & (point > cfg.collision_lower_limits)).all():
            return False
        if point[2] < self._ee_underground_limit():
            return False
        value = self._tensor(point)
        sphere = cartesian_to_spherical(value)
        self.curr_ee_goal_cart.copy_(value)
        for target in (self.curr_ee_goal_sphere, self._ee_start_sphere, self._ee_goal_sphere):
            target.copy_(sphere)
        self._arm_goal_timer.zero_()
        self._traj_steps.fill_(1)
        self._traj_total_steps.fill_(self._held_steps)
        return True

    def set_ee_goal_quat(self, quat):
        value = self._tensor(quat).reshape(4)
        value = value / value.norm()
        self.ee_goal_orn_quat.copy_(value)
        w, x, y, z = value.unbind()
        self.ee_goal_orn_euler.copy_(torch.stack((
            torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            (2 * (w * y - x * z)).clamp(-1, 1).asin(),
            torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        )))

    def reset(self, env_ids=None, *, publish_metrics=True):
        mask = self._reset_mask_buffer.resolve(env_ids, owner="task command reset")
        if self.phase is not None:
            self.phase.masked_fill_(mask, 0)
        for value in (self.plan_raw, self.previous_plan_raw, self.pitch_roll):
            value.masked_fill_(mask[:, None], 0)
        self._resetting = True
        try:
            result = CommandTerm.reset(self, env_ids, publish_metrics=publish_metrics)
        finally:
            self._resetting = False
        curriculum = self._task_cfg.curriculum_config
        if curriculum.enable:
            self._advance_curriculum(mask)
        self._episode_tracking_sum.masked_fill_(mask, 0)
        self._episode_steps.masked_fill_(mask, 0)
        return result

    def record_tracking(self, value):
        if self._task_cfg.curriculum_config.enable:
            self._episode_tracking_sum.add_(value)

    def _advance_curriculum(self, mask):
        cfg = self._task_cfg
        curriculum = cfg.curriculum_config
        per_step = self._episode_tracking_sum / self._episode_steps.clamp_min(1)
        mean = (torch.where(mask, per_step, 0).sum() / mask.sum().clamp_min(1)).item()
        if mean > float(curriculum.threshold):
            low, high = (np.asarray(bound, dtype=np.float64) for bound in cfg.command_config.vel_limit)
            step = np.asarray(curriculum.step_size, dtype=np.float64)
            limit = np.asarray(curriculum.max_vel_limit, dtype=np.float64)
            cfg.command_config.vel_limit = [
                np.clip(low - step, -limit, 0).tolist(), np.clip(high + step, 0, limit).tolist()
            ]
            self.sampler.velocity_bounds.copy_(self._tensor(cfg.command_config.vel_limit))
            self._expansion_count += 1
            print(
                f"[curriculum] step {self._env.common_step_counter}: vel_limit -> "
                f"low={cfg.command_config.vel_limit[0]} high={cfg.command_config.vel_limit[1]} "
                f"(expansion #{self._expansion_count}, batch mean {mean:.3f})"
            )

    def _command_is_moving(self, commands):
        return self.sampler.moving(commands[:, :3])

    def _gait_is_active(self, commands):
        return self.sampler.gait_active(commands)

    def clock_inputs(self):
        phase = torch.where(self.vel_command_b.norm(dim=-1, keepdim=True) < 0.1, 0.25, self.feet_phase)
        clock = (2 * torch.pi * phase).sin()
        if self._task_cfg.asset.wheel_joint_names:
            clock = clock * self._gait_is_active(self.vel_command_b)[:, None]
        return clock

    def desired_contact(self, kappa):
        phase = torch.where(self.vel_command_b.norm(dim=-1, keepdim=True) < 0.1, 0.25, self.feet_phase)
        phase = phase.remainder(1)
        window = torch.special.ndtr(phase / kappa) * torch.special.ndtr((0.5 - phase) / kappa)
        return (window + torch.special.ndtr((phase - 1) / kappa) *
                torch.special.ndtr((1.5 - phase) / kappa)).clamp(0, 1)

    def _write_feet_phase(self, mask):
        if self.phase is not None:
            _masked_write(self.feet_phase, mask, (self.phase[:, None] + self.sampler.diagonal_feet).remainder(1))

    def _sample_velocity_masked(self, mask):
        velocity = self.sampler.velocity(self.num_envs, self.sampler.velocity_bounds)
        _masked_write(self.vel_command_b, mask, velocity)

    def _resample_command(self, mask):
        if not self._hold_velocity_command:
            if self._resetting and self._masked_autoreset:
                self._sample_velocity_masked(mask)
            else:
                self._velocity_step(mask)
        if self._resetting:
            # Sensors are refreshed by UniLab before post_compute_reset.
            self._pending_ee_reset.logical_or_(mask)
            self._write_feet_phase(mask)

    def _update_command(self):
        if self._hold_ee_command:
            self._advance_clocks()
        else:
            self._clock_step()
        self._log_command_state()

    def _advance_clocks(self):
        cfg = self._task_cfg
        if self.phase is not None:
            self.phase.add_(cfg.ctrl_dt * self.gait_frequency).remainder_(1)
            if cfg.asset.wheel_joint_names:
                self.phase.masked_fill_(~self._gait_is_active(self.vel_command_b), 0)
            self.feet_phase.copy_((self.phase[:, None] + self.sampler.diagonal_feet).remainder(1))
        if not self._hold_ee_command:
            self._arm_goal_timer.add_(1)
            self._start_trajectory(self._arm_goal_timer >= self._traj_total_steps, self._ee_goal_sphere)
            fraction = (self._arm_goal_timer / self._traj_steps).clamp(0, 1)[:, None]
            self.curr_ee_goal_sphere.copy_(torch.lerp(self._ee_start_sphere, self._ee_goal_sphere, fraction))
            self.curr_ee_goal_cart.copy_(spherical_to_cartesian(self.curr_ee_goal_sphere))
        if cfg.curriculum_config.enable:
            self._episode_steps.add_(1)

    def _set_orientation(self, mask, *, held=False):
        angles = self.sampler.default_orientation
        if not held:
            angles = self.sampler.orientation(self.num_envs)
        _masked_write(self.ee_goal_orn_euler, mask, angles)
        _masked_write(self.ee_goal_orn_quat, mask, euler_quat(angles))

    def _start_trajectory(self, mask, starts):
        _masked_write(self._ee_start_sphere, mask, starts)
        _masked_write(self._ee_goal_sphere, mask, self.sampler.goal(starts))
        travel, total = self.sampler.timing(self.num_envs)
        _masked_write(self._traj_steps, mask, travel)
        _masked_write(self._traj_total_steps, mask, total)
        self._arm_goal_timer.masked_fill_(mask, 0)
        self._set_orientation(mask)

    def _sensor(self, names):
        return tuple(self._env.backend.get_sensor_view(name, device=self._device) for name in names)

    def ee_yaw_pose(self):
        root, quat = self._sensor(self._robot_data.root.names[:2])
        return self._ee_yaw_pose(root, quat)

    def _ee_yaw_pose(self, root, quat):
        return self._ee_yaw_pose_from_body(root, quat, *self._sensor(self._tcp_view.names))

    def _ee_yaw_pose_from_body(self, root, quat, body, rotation):
        tcp = body + rotate(rotation, self._tcp_offset)
        tcp_rot = multiply(rotation, self._tcp_rotation)
        return yaw_pose(root, quat, tcp, tcp_rot, self.reference_height)

    def post_compute_reset(self):
        mask = self._pending_ee_reset
        position, _ = self.ee_yaw_pose()
        initial = cartesian_to_spherical(position)
        if self._hold_ee_command:
            _masked_write(self._ee_start_sphere, mask, initial)
            _masked_write(self._ee_goal_sphere, mask, initial)
            self._traj_steps.masked_fill_(mask, 1)
            self._traj_total_steps.masked_fill_(mask, self._held_steps)
            self._arm_goal_timer.masked_fill_(mask, 0)
            self._set_orientation(mask, held=self._hold_ee_command)
        else:
            self._start_trajectory(mask, initial)
        _masked_write(self.curr_ee_goal_sphere, mask, initial)
        _masked_write(self.curr_ee_goal_cart, mask, position)
        mask.zero_()
        if self._masked_autoreset:
            self._publish_goals(*self._sensor(self._robot_data.root.names[:2]))
        else:
            self.post_compute()

    def post_compute(self):
        root, quat = self._sensor(self._robot_data.root.names[:2])
        self._publish_step(root, quat)

    def _publish_goals(self, root, quat):
        yaw = yaw_quat(heading(quat))
        world = rotate(yaw, self.curr_ee_goal_cart)
        world[:, :2].add_(root[:, :2])
        self.curr_ee_goal_world.copy_(world + self._world_ref)
        self.ee_goal_quat_world.copy_(multiply(yaw, self.ee_goal_orn_quat))

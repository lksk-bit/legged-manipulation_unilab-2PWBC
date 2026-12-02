"""Device-resident command clocks for the MJWarp collector."""

import numpy as np
import torch
from unilab.managers.command_manager import CommandTerm

from legged_manipulation_unilab.algos.wbc2p.cuda_graph import CudaGraph
from legged_manipulation_unilab.algos.wbc2p.geometry import (
    heading,
    multiply,
    rotate,
    tool_angles,
    yaw_pose,
    yaw_quat,
)
from legged_manipulation_unilab.tasks.geometry import cartesian_to_spherical, spherical_to_cartesian
from legged_manipulation_unilab.tasks.go2_arm.manager_env import (
    Go2ArmManipLocoCommand,
    clip_ee_goal_cart,
)


def _euler_quat(angles):
    roll, pitch, yaw = (angles / 2).unbind(-1)
    cr, cp, cy = roll.cos(), pitch.cos(), yaw.cos()
    sr, sp, sy = roll.sin(), pitch.sin(), yaw.sin()
    return torch.stack((
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ), -1)


def _masked_write(target, mask, value):
    if target.ndim == 2:
        mask = mask[:, None]
    target.copy_(torch.where(mask, value, target))


class DeviceCommand(Go2ArmManipLocoCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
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

        task = self._task_cfg
        cmd, goal = task.command_config, task.goal_ee
        self._velocity_bounds = self._tensor(cmd.vel_limit)
        self._gait_thresholds = self._tensor(
            (cmd.gait_x_threshold, cmd.gait_lateral_threshold, cmd.gait_yaw_threshold)
        )
        self._goal_bounds = self._tensor(
            (goal.sphere_l_range, goal.sphere_phi_range, goal.sphere_theta_range)
        ).T.contiguous()
        self._orientation_bounds = self._tensor((goal.delta_orn_r, goal.delta_orn_p, goal.delta_orn_y)).T.contiguous()
        self._default_orientation = self._tensor((goal.default_orn_roll, goal.arm_induced_pitch, 0.0))
        self._default_quat = _euler_quat(self._default_orientation)
        self._timing_bounds = self._tensor((goal.traj_time_range, goal.hold_time_range)).T.contiguous()
        self._collision_bounds = self._tensor((goal.collision_lower_limits, goal.collision_upper_limits))
        self._collision_fraction = torch.linspace(
            0, 1, max(2, goal.num_collision_check_samples), device=self._device
        )[None, None, :, None]
        self._diagonal_feet = self._tensor((0.5, 0.0, 0.0, 0.5))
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
        low, high = self._velocity_bounds.unbind()
        self.vel_command_b.copy_(self._tensor(command).reshape(3).clamp(low, high))

    def enable_ee_hold(self):
        self._hold_ee_command = True
        self.ee_goal_orn_euler.copy_(self._default_orientation)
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
            self._velocity_bounds.copy_(self._tensor(cfg.command_config.vel_limit))
            self._expansion_count += 1
            print(
                f"[curriculum] step {self._env.common_step_counter}: vel_limit -> "
                f"low={cfg.command_config.vel_limit[0]} high={cfg.command_config.vel_limit[1]} "
                f"(expansion #{self._expansion_count}, batch mean {mean:.3f})"
            )

    def _uniform(self, bounds, shape):
        low, high = bounds.unbind()
        return self._rng.random(shape) * (high - low) + low

    def _command_is_moving(self, commands):
        moving = (commands[:, :3].abs() > 0.1).any(-1)
        if self._task_cfg.asset.wheel_joint_names and self.phase is not None:
            moving |= self._gait_is_active(commands)
        return moving

    def _gait_is_active(self, commands):
        return (commands[:, :3].abs() > self._gait_thresholds).any(-1) & (self.gait_frequency > 0)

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
            _masked_write(self.feet_phase, mask, (self.phase[:, None] + self._diagonal_feet).remainder(1))

    def _sample_velocity_masked(self, mask):
        cfg = self._task_cfg.command_config
        n = self.num_envs
        command = self._uniform(self._velocity_bounds, (n, 3))
        pure_x = getattr(cfg, "pure_x_command_prob", 0.0)
        if pure_x:
            forward = self._rng.random(n) < pure_x
            command[:, 1:].masked_fill_(forward[:, None], 0)
        moving = self._command_is_moving(command)
        if cfg.zero_command_prob:
            moving &= self._rng.random(n) >= cfg.zero_command_prob
        _masked_write(self.vel_command_b, mask, command * moving[:, None])
        if self._task_cfg.arm_stage.freeze_arm_joints:
            _masked_write(self.pitch_roll, mask, self._rng.random((n, 2)) * 0.8 - 0.4)

    def _resample_command(self, mask):
        if not self._hold_velocity_command:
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
            self.feet_phase.copy_((self.phase[:, None] + self._diagonal_feet).remainder(1))
        if not self._hold_ee_command and not cfg.arm_stage.disable_ee_goal_trajectory:
            self._arm_goal_timer.add_(1)
            self._start_trajectory(self._arm_goal_timer >= self._traj_total_steps, self._ee_goal_sphere)
            fraction = (self._arm_goal_timer / self._traj_steps).clamp(0, 1)[:, None]
            self.curr_ee_goal_sphere.copy_(torch.lerp(self._ee_start_sphere, self._ee_goal_sphere, fraction))
            self.curr_ee_goal_cart.copy_(spherical_to_cartesian(self.curr_ee_goal_sphere))
        if cfg.curriculum_config.enable:
            self._episode_steps.add_(1)

    def _sample_device_goals(self, starts):
        cfg = self._task_cfg.goal_ee
        candidates = self._uniform(self._goal_bounds, (self.num_envs, max(1, cfg.num_resample_attempts), 3))
        start = starts[:, None, None, :]
        path = torch.lerp(start, candidates[:, :, None, :], self._collision_fraction)
        cart = spherical_to_cartesian(path)
        lower, upper = self._collision_bounds.unbind()
        inside = ((cart > lower) & (cart < upper)).all(-1)
        valid = ~(inside | (cart[..., 2] < self._ee_underground_limit())).any(-1)
        # argmax selects the first safe candidate, with the original
        # fallback to the last target when no path was found.
        first = valid.to(torch.int32).argmax(-1).view(-1, 1, 1).expand(-1, 1, 3)
        return torch.where(valid.any(-1, keepdim=True), candidates.gather(1, first).squeeze(1), starts)

    def _set_orientation(self, mask, *, held=False):
        angles = self._default_orientation
        if not held:
            angles = angles + self._uniform(self._orientation_bounds, (self.num_envs, 3))
        _masked_write(self.ee_goal_orn_euler, mask, angles)
        _masked_write(self.ee_goal_orn_quat, mask, _euler_quat(angles))

    def _start_trajectory(self, mask, starts):
        _masked_write(self._ee_start_sphere, mask, starts)
        _masked_write(self._ee_goal_sphere, mask, self._sample_device_goals(starts))
        timing = (self._uniform(self._timing_bounds, (self.num_envs, 2)) / self._ctrl_dt).round().int()
        travel, hold = timing.unbind(-1)
        travel = travel.clamp_min(1)
        _masked_write(self._traj_steps, mask, travel)
        _masked_write(self._traj_total_steps, mask, travel + hold.clamp_min(0))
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
        stage = self._task_cfg.arm_stage
        if self._hold_ee_command or stage.disable_ee_goal_trajectory:
            _masked_write(self._ee_start_sphere, mask, initial)
            _masked_write(self._ee_goal_sphere, mask, initial)
            self._traj_steps.masked_fill_(mask, 1)
            self._traj_total_steps.masked_fill_(mask, self._held_steps if self._hold_ee_command else 1)
            self._arm_goal_timer.masked_fill_(mask, 0)
            self._set_orientation(mask, held=self._hold_ee_command)
        else:
            self._start_trajectory(mask, initial)
        _masked_write(self.curr_ee_goal_sphere, mask, initial)
        _masked_write(self.curr_ee_goal_cart, mask, position)
        mask.zero_()
        self.post_compute()

    def post_compute(self):
        stage = self._task_cfg.arm_stage
        root, quat = self._sensor(self._robot_data.root.names[:2])
        tcp = self._sensor(self._tcp_view.names) if stage.freeze_arm_joints and stage.disable_ee_goal_trajectory else ()
        self._publish_step(root, quat, *tcp)

    def _publish_goals(self, root, quat, *tcp):
        yaw = yaw_quat(heading(quat))
        if tcp:
            position, _ = self._ee_yaw_pose_from_body(root, quat, *tcp)
            self.curr_ee_goal_cart.copy_(position)
            self.curr_ee_goal_sphere.copy_(cartesian_to_spherical(position))
        world = rotate(yaw, self.curr_ee_goal_cart)
        world[:, :2].add_(root[:, :2])
        self.curr_ee_goal_world.copy_(world + self._world_ref)
        self.ee_goal_quat_world.copy_(multiply(yaw, self.ee_goal_orn_quat))

"""Shared tensor samplers for real and imagined velocity and EE commands."""

import torch

from legged_manipulation_unilab.tasks.geometry import spherical_to_cartesian


def euler_quat(angles):
    roll, pitch, yaw = (angles / 2).unbind(-1)
    cr, cp, cy = roll.cos(), pitch.cos(), yaw.cos()
    sr, sp, sy = roll.sin(), pitch.sin(), yaw.sin()
    return torch.stack(
        (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ),
        -1,
    )


class CommandSampler:
    def __init__(self, cfg, dt, underground_limit, device, rng):
        self.cfg, self.dt = cfg, dt
        self.underground_limit, self._rng = underground_limit, rng
        cmd, goal = cfg.command_config, cfg.goal_ee

        def tensor(values):
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        self.velocity_bounds = tensor(cmd.vel_limit)
        self._gait_thresholds = tensor(
            (cmd.gait_x_threshold, cmd.gait_lateral_threshold, cmd.gait_yaw_threshold)
        )
        self._goal_bounds = tensor(
            (goal.sphere_l_range, goal.sphere_phi_range, goal.sphere_theta_range)
        ).T.contiguous()
        self._orientation_bounds = tensor(
            (goal.delta_orn_r, goal.delta_orn_p, goal.delta_orn_y)
        ).T.contiguous()
        self.default_orientation = tensor((goal.default_orn_roll, goal.arm_induced_pitch, 0.0))
        self._timing_bounds = tensor((goal.traj_time_range, goal.hold_time_range)).T.contiguous()
        self._collision_bounds = tensor((goal.collision_lower_limits, goal.collision_upper_limits))
        self._collision_fraction = torch.linspace(
            0, 1, max(2, goal.num_collision_check_samples), device=device
        )[None, None, :, None]
        self.diagonal_feet = tensor((0.5, 0.0, 0.0, 0.5))

    def _uniform(self, bounds, shape):
        low, high = bounds.unbind()
        return self._rng.random(shape) * (high - low) + low

    def gait_active(self, commands):
        return (commands[..., :3].abs() > self._gait_thresholds).any(-1) & (
            self.cfg.command_config.gait_frequency > 0
        )

    def moving(self, command):
        moving = (command.abs() > 0.1).any(-1)
        if self.cfg.asset.wheel_joint_names and self.cfg.command_config.enable_gait_phase:
            moving |= self.gait_active(command)
        return moving

    def velocity(self, n, bounds):
        cfg = self.cfg.command_config
        command = self._uniform(bounds, (n, 3))
        pure_x = getattr(cfg, "pure_x_command_prob", 0.0)
        if pure_x:
            forward = self._rng.random(n) < pure_x
            command[:, 1:].masked_fill_(forward[:, None], 0)
        moving = self.moving(command)
        if cfg.zero_command_prob:
            moving &= self._rng.random(n) >= cfg.zero_command_prob
        return command * moving[:, None]

    def goal(self, starts):
        cfg = self.cfg.goal_ee
        candidates = self._uniform(
            self._goal_bounds, (len(starts), max(1, cfg.num_resample_attempts), 3)
        )
        start = starts[:, None, None, :]
        path = torch.lerp(start, candidates[:, :, None, :], self._collision_fraction)
        cart = spherical_to_cartesian(path)
        lower, upper = self._collision_bounds.unbind()
        inside = ((cart > lower) & (cart < upper)).all(-1)
        valid = ~(inside | (cart[..., 2] < self.underground_limit)).any(-1)
        # Keep the previous goal if none of the sampled paths is safe.
        first = valid.to(torch.int32).argmax(-1).view(-1, 1, 1).expand(-1, 1, 3)
        return torch.where(
            valid.any(-1, keepdim=True), candidates.gather(1, first).squeeze(1), starts
        )

    def orientation(self, count):
        return self.default_orientation + self._uniform(self._orientation_bounds, (count, 3))

    def timing(self, count):
        times = (self._uniform(self._timing_bounds, (count, 2)) / self.dt).round().int()
        travel, hold = times.unbind(-1)
        travel = travel.clamp_min(1)
        return travel, travel + hold.clamp_min(0)

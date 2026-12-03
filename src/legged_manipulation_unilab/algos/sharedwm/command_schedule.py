"""Advance replayed command clocks on the learner device, independent of physics."""

import math

import torch
from unilab.managers.rng import ManagerRng

from legged_manipulation_unilab.tasks.geometry import spherical_to_cartesian
from legged_manipulation_unilab.tasks.go2_arm.command_sampling import CommandSampler, euler_quat

from .cuda_graph import CudaGraph
from .geometry import tool_angles


class ImaginedCommandSchedule:
    def __init__(self, bridge, horizon, device, seed, *, cuda_graph):
        self.command = bridge.command
        self.cfg = bridge.env.cfg
        self.dt = float(bridge.env.step_dt)
        self.horizon = horizon
        self.rng = ManagerRng.seeded(seed, device=device)
        self.sampler = CommandSampler(
            self.cfg, self.dt, self.command._ee_underground_limit(), device, self.rng
        )
        self.fields = bridge.command_fields
        self.widths = tuple(
            math.prod(getattr(self.command, name).shape[1:]) for name in self.fields
        )
        self.resample_range = self.command._resampling_time_range
        # Each row can switch at most once per block for each clock. Draw the
        # next safe waypoint once for the block instead of checking candidate
        # collision paths for every row at every imagined timestep.
        goal = self.cfg.goal_ee
        min_travel = max(1, math.floor(goal.traj_time_range[0] / self.dt))
        min_hold = max(0, math.floor(goal.hold_time_range[0] / self.dt))
        min_vel = max(1, math.floor(self.resample_range[0] / self.dt) - 1)
        self.block = min(min_travel + min_hold, min_vel)
        self.cuda_graph = cuda_graph
        self.graph = self.graph_key = None

    def __call__(self, snapshot):
        bounds = self.sampler.velocity_bounds
        if self.cfg.curriculum_config.enable:
            real = getattr(self.command, "sampler", None)
            bounds = (
                real.velocity_bounds.to(snapshot.device)
                if real is not None
                else torch.as_tensor(self.cfg.command_config.vel_limit, device=snapshot.device)
            )
        if not self.cuda_graph:
            return self._schedule(snapshot, bounds)
        key = (snapshot.shape, self.command._hold_velocity_command, self.command._hold_ee_command)
        if self.graph is None or self.graph_key != key:
            self.graph = CudaGraph(
                self._schedule, snapshot.device, generators=(self.rng.generator,)
            )
            self.graph_key = key
        return self.graph(snapshot, bounds)

    def _schedule(self, snapshot, bounds):
        fields = dict(zip(self.fields, snapshot.split(self.widths, -1), strict=True))
        n = len(snapshot)
        vel = fields["vel_command_b"]
        left = fields["time_left"]
        phase, feet = fields.get("phase"), fields["feet_phase"]
        phase_step = self.cfg.ctrl_dt * self.command.gait_frequency
        start, goal = fields["_ee_start_sphere"], fields["_ee_goal_sphere"]
        age, travel, total = (
            fields[k].int() for k in ("_arm_goal_timer", "_traj_steps", "_traj_total_steps")
        )
        angles = tool_angles(fields["ee_goal_orn_quat"])
        cart = fields["curr_ee_goal_cart"]
        hold_vel, hold_ee = self.command._hold_velocity_command, self.command._hold_ee_command
        frames = [torch.cat((vel, fields["pitch_roll"], feet, cart, angles), -1).unsqueeze(0)]
        for offset in range(0, self.horizon, self.block):
            length = min(self.block, self.horizon - offset)
            if hold_vel:
                next_vel, next_left = vel, left
            else:
                low, high = self.resample_range
                next_vel = self.sampler.velocity(n, bounds)
                next_left = self.rng.uniform(low, high, (n, 1))
            velocities, phases = [], []
            for _ in range(length):
                if not hold_vel:
                    left = left - self.dt
                    expired = left <= 0
                    vel = torch.where(expired, next_vel, vel)
                    left = torch.where(expired, next_left, left)
                velocities.append(vel)
                if phase is not None:
                    phase = (phase + phase_step).remainder(1)
                    if self.cfg.asset.wheel_joint_names:
                        phase = phase.masked_fill(~self.sampler.gait_active(vel)[:, None], 0)
                    feet = (phase + self.sampler.diagonal_feet).remainder(1)
                phases.append(feet)

            if hold_ee:
                carts, orientations = cart.expand(length, -1, -1), angles.expand(length, -1, -1)
            else:
                next_goal = self.sampler.goal(goal)
                next_travel, next_total = (x[:, None] for x in self.sampler.timing(n))
                next_angles = tool_angles(euler_quat(self.sampler.orientation(n)))
                ticks = torch.arange(1, length + 1, device=snapshot.device)[:, None, None]
                # The switch step publishes the previous goal at age zero.
                switch_at = (total - age).clamp_min(1)
                switched = ticks >= switch_at
                ages = torch.where(switched, ticks - switch_at, age + ticks)
                durations = torch.where(switched, next_travel, travel)
                starts, goals = (
                    torch.where(switched, goal, start),
                    torch.where(switched, next_goal, goal),
                )
                carts = spherical_to_cartesian(
                    torch.lerp(starts, goals, (ages / durations).clamp(0, 1))
                )
                orientations = torch.where(switched, next_angles, angles)
                age, travel, total = (
                    ages[-1],
                    durations[-1],
                    torch.where(switched[-1], next_total, total),
                )
                start, goal, angles = starts[-1], goals[-1], orientations[-1]
            frames.append(
                torch.cat(
                    (
                        torch.stack(velocities),
                        fields["pitch_roll"].expand(length, -1, -1),
                        torch.stack(phases),
                        carts,
                        orientations,
                    ),
                    -1,
                )
            )
        return torch.cat(frames)

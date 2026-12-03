"""Alternating supervised dynamics and actor-critic BPTT.

SuperMimic's multi-step Bryson-weighted state loss, survival-masked
differentiable return, critic bootstrap and soft-done GAE are adapted to
separate RoboDuet objectives. Real dynamics is never in an actor graph.
"""

from __future__ import annotations

from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch._functorch import config as functorch_config
from torch.nn.functional import binary_cross_entropy

from .bridge import ANG, LIN, POS, QUAT
from .command_schedule import ImaginedCommandSchedule
from .cuda_graph import CudaGraph
from .geometry import inverse, multiply
from .model import DualPolicy, Dynamics, mlp, run_mlp, wheel_action_bounds


def soft_gae(values, last_value, rewards, done, gamma, lam):
    advantage = 0.0
    returns = []
    for value, reward, termination in reversed(list(zip(values, rewards, done, strict=True))):
        discount = gamma * (1 - termination)
        advantage = reward + discount * (last_value + lam * advantage) - value
        returns.append(value + advantage)
        last_value = value
    return torch.stack(returns[::-1])


def survival_prefix(probability):
    # The eager cumprod backward probes for zeros on the host. A rollout can
    # legitimately have zero survival, so keep the exact product recurrence.
    result = []
    alive = torch.ones_like(probability[0])
    for step in probability.unbind():
        alive = alive * (1 - step)
        result.append(alive)
    return torch.stack(result)


class Learner:
    def __init__(self, task, bridge, cfg, device):
        self.cfg, self.task, self.bridge = cfg, task, bridge
        self.device = torch.device(device)
        self.layout = bridge.layout
        self.rng = np.random.default_rng(int(cfg.algo.seed) + 1)
        context_dim = bridge.context().shape[-1]
        self.world = Dynamics(
            cfg.world_model.hidden_dims, task.dt, task.cfg.sim_substeps, context_dim, self.layout
        ).to(device)
        self.policy = DualPolicy(
            task.defaults,
            cfg.policy.history_length,
            cfg.policy.hidden_dims,
            cfg.policy.planner_scale,
            task.cfg.control_config.clip_actions,
            bf16=True,
            wheel_bounds=wheel_action_bounds(bridge.env),
            has_gait_phase=bridge.command.phase is not None,
            gait_thresholds=(
                (task.cfg.command_config.gait_x_threshold,
                 task.cfg.command_config.gait_lateral_threshold,
                 task.cfg.command_config.gait_yaw_threshold)
                if task.cfg.asset.wheel_joint_names else None
            ),
        ).to(device)
        self.names = ("leg", "arm")
        critic_width = self.world.rep_dim + self.layout.joint_count + bridge.command_dim + 4 + context_dim + 1 + 7
        self.critics = nn.ModuleDict(
            {name: mlp(critic_width, cfg.policy.hidden_dims, 1) for name in self.names}
        ).to(device)
        for critic in self.critics.values():
            nn.init.zeros_(critic[-1].weight)
            nn.init.zeros_(critic[-1].bias)
        self.modules = {"world_model": self.world, "leg_actor": self.policy.leg, "arm_actor": self.policy.arm}
        rates = {
            "world_model": cfg.world_model.learning_rate,
            "leg_actor": cfg.optimizer.leg_lr,
            "arm_actor": cfg.optimizer.arm_lr,
        }
        for name in self.names:
            self.modules[f"{name}_critic"] = self.critics[name]
            rates[f"{name}_critic"] = cfg.optimizer.critic_lr
        self.cuda_graph = self.device.type == "cuda" and cfg.training.get("cuda_graph", False)
        self.device_schedule = (
            ImaginedCommandSchedule(
                bridge, int(cfg.bptt.horizon), self.device, int(cfg.algo.seed) + 1,
                cuda_graph=self.cuda_graph,
            ) if self.device.type == "cuda" else None
        )
        self.optimizers = {
            k: torch.optim.Adam(
                m.parameters(), lr=rates[k], betas=(0.9, 0.95),
                fused=True if self.cuda_graph else None, capturable=self.cuda_graph,
            )
            for k, m in self.modules.items()
        }

        # Only policy, control, and dynamics recur. Evaluate FK and rewards
        # across the whole trajectory in a single batched tensor program.
        self.wm_loss = self.dynamics_loss
        self.imag_step = self.imagined_transition
        self.imag_rewards = self.imagined_rewards
        if cfg.training.compile:
            # Our outer graphs own capture, including the backward and the
            # optimizer. Keep Inductor from launching nested CUDA Graphs.
            options = (
                {"triton.cudagraphs": False}
                if self.cuda_graph and cfg.training.compile_backend == "inductor" else None
            )
            self.wm_loss = torch.compile(
                self.wm_loss, backend=cfg.training.compile_backend, fullgraph=True, options=options
            )
            self.imag_step = torch.compile(
                self.imag_step, backend=cfg.training.compile_backend, fullgraph=True, options=options
            )
            self.imag_rewards = torch.compile(
                self.imag_rewards, backend=cfg.training.compile_backend, fullgraph=True, options=options
            )

        self.wm_update = self._wm_update
        self.actor_update = self._actor_update
        self.critic_update = self._critic_update
        if self.cuda_graph:
            self._invalid_gradient = torch.zeros((), device=self.device)
            self.wm_update = CudaGraph(self._wm_update, self.device)
            self.actor_update = CudaGraph(self._actor_update, self.device)
            self.critic_update = CudaGraph(self._critic_update, self.device)

    def dynamics_loss(self, start, action, context, targets):
        predictions = []
        pred = start
        for target, dynamics_context in zip(action.unbind(), context.unbind(), strict=True):
            pred = self.world(pred, target, dynamics_context)
            predictions.append(pred)
        pred = torch.stack(predictions)
        rotation_error = 2 * multiply(inverse(targets[..., QUAT]), pred[..., QUAT])[..., 1:]
        sensor_error = (
            pred[..., self.layout.dq.stop:] - targets[..., self.layout.dq.stop:]
        ) / self.world.sensor_norm.scale().clamp_min(0.1)
        joint_error = pred[..., self.layout.q] - targets[..., self.layout.q]
        wheels = self.layout.wheels
        if wheels.start != wheels.stop:
            joint_error = torch.cat((joint_error[..., :wheels.start], joint_error[..., wheels.stop:]), -1)
        groups = {
            "root_position": (pred[..., POS] - targets[..., POS]) / 0.01,
            "root_orientation": rotation_error / 0.02,
            "root_velocity": pred[..., LIN] - targets[..., LIN],
            "root_angular_velocity": (pred[..., ANG] - targets[..., ANG]) / 3.14,
            "joint_position": joint_error / 0.1,
            "joint_velocity": (pred[..., self.layout.dq] - targets[..., self.layout.dq]) / 3.14,
            "sensors": torch.cat(
                (
                    sensor_error[..., : self.layout.collision.start - self.layout.dq.stop],
                    sensor_error[..., self.layout.collision.stop - self.layout.dq.stop :],
                ),
                -1,
            ),
        }
        squared = {name: error.square().mean() for name, error in groups.items()}
        collision = binary_cross_entropy(pred[..., self.layout.collision], targets[..., self.layout.collision])
        channels = sum(error.shape[-1] for error in groups.values())
        loss = (
            sum(squared[name] * error.shape[-1] for name, error in groups.items()) / channels
            + collision
        )
        return loss, pred[-1].detach(), {**squared, "collision": collision}

    def train_dynamics(self, batch, *, diagnostics=True):
        self.world.requires_grad_(True)
        targets = batch["next_state"]
        loss, prediction, groups = self.wm_update(
            batch["state"][0], batch["target"], batch["context"], targets
        )
        if not diagnostics:
            return {}
        with torch.no_grad():
            pred_ee, _ = self.task.ee(prediction)
            true_ee, _ = self.task.ee(targets[-1])
            ee_error = (pred_ee - true_ee).norm(dim=-1).mean()
        stats = {
            "WorldModel/final_ee_error_m": ee_error,
            "WorldModel/loss": loss,
            **{f"WorldModel/{k}": v for k, v in groups.items()},
        }
        wheels = self.layout.wheels
        if wheels.start != wheels.stop:
            velocities = slice(self.layout.dq.start + wheels.start, self.layout.dq.start + wheels.stop)
            wheel_error = prediction[..., velocities] - targets[-1, ..., velocities]
            stats["WorldModel/final_wheel_velocity_rmse_rad_s"] = wheel_error.square().mean().sqrt()
        return stats

    def _wm_update(self, start, action, context, targets):
        loss, prediction, groups = self.wm_loss(start, action, context, targets)
        self.optimize("world_model", loss)
        return loss.detach(), prediction, {name: value.detach() for name, value in groups.items()}

    def _check_gradient(self, norm):
        if self.cuda_graph:
            invalid = (~norm.isfinite()).float()
            torch.maximum(self._invalid_gradient, invalid, out=self._invalid_gradient)

    def _optimizer_step(self, key):
        opt = self.optimizers[key]
        if self.cuda_graph:
            # Fused Adam reads this device flag and skips both parameter and
            # moment updates. A bad Actor gradient vetoes both Actor steps.
            opt.found_inf = self._invalid_gradient
        try:
            opt.step()
        finally:
            if self.cuda_graph:
                del opt.found_inf

    def check_gradients(self):
        if self.cuda_graph and self._invalid_gradient.item():
            raise FloatingPointError("SharedWM detected a non-finite gradient norm")

    def optimize(self, key, loss):
        opt = self.optimizers[key]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            self.modules[key].parameters(), 1.0, error_if_nonfinite=not self.cuda_graph,
        )
        self._check_gradient(norm)
        self._optimizer_step(key)

    def critic_obs(self, state, controller, task_command, context, elapsed, ee):
        position, quat = ee
        return torch.cat(
            (
                self.world.state_norm(self.world.represent(state)),
                controller[..., :self.layout.joint_count],
                task_command,
                position,
                quat,
                state[..., self.layout.force].unflatten(-1, (4, 3)).norm(dim=-1) / 30,
                self.world.context_norm(context),
                (elapsed * self.task.dt / self.task.cfg.max_episode_seconds).unsqueeze(-1),
            ),
            -1,
        )

    def imagined_transition(self, state, controller, context, command, history):
        action, plan, raw_plan, history = self.policy(
            state[..., self.layout.q], state[..., self.layout.dq], state[..., QUAT], controller[..., :self.layout.joint_count], command, history
        )
        target, next_controller = self.task.control(action, controller, command, raw_plan)
        next_state = self.world(state, target, context)
        return next_state, next_controller, history, plan

    def imagined_rewards(self, state, next_state, command, plan, controller, next_controller, elapsed):
        kinematics = self.task.kinematics(next_state)
        ee = self.task.ee(next_state, kinematics)
        leg, arm = self.task.rewards(
            state, next_state, command, plan, controller, next_controller, kinematics, ee
        )
        done = self.task.termination(next_state, elapsed + 1)
        return leg, arm, done, ee

    def train_policies(self, batch, *, defer_metrics=False):
        # The two actors backpropagate twice through the same compiled rollout.
        context = (
            functorch_config.patch(donated_buffer=False)
            if self.cfg.training.compile
            else nullcontext()
        )
        with context:
            return self._train_policies(batch, defer_metrics)

    def _train_policies(self, batch, defer_metrics):
        schedule_start = self._mark()
        snapshot = batch["command_state"][0]
        if self.device_schedule is None:
            schedule = torch.as_tensor(self.bridge.command_schedule(
                snapshot.numpy(), self.cfg.bptt.horizon + 1, self.rng
            ), device=self.device)
        else:
            schedule = self.device_schedule(snapshot)
        schedule_end = self._mark()
        self.world.requires_grad_(False)
        self.critics.requires_grad_(False)
        s, ctrl, context, elapsed = (
            batch[k][0] for k in ("state", "controller", "context", "elapsed")
        )
        logs, critic_inputs, marks = self.actor_update(
            s, ctrl, context, elapsed, batch["leg_frame"], batch["arm_frame"], schedule,
        )
        self.critics.requires_grad_(True)
        critic_start = self._mark()
        critic_logs = self.critic_update(*critic_inputs)
        finished = self._mark()
        rollout_start, actor_start, actor_end, backward_marks = marks
        timings = {
            "Perf/bptt_schedule_time": (schedule_start, schedule_end),
            "Perf/bptt_rollout_time": (rollout_start, actor_start),
            "Perf/bptt_actor_time": (actor_start, actor_end),
            "Perf/bptt_critic_time": (critic_start, finished),
            **{f"Perf/bptt_{name}_backward_time": span for name, span in backward_marks.items()},
        }
        if not defer_metrics:
            if self.device.type == "cuda":
                finished.synchronize()
            self.check_gradients()
            timings = {key: self._elapsed_time(*span) for key, span in timings.items()}
        return {**logs, **critic_logs, **timings}

    def _mark(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True, external=self.cuda_graph)
            event.record(torch.cuda.current_stream(self.device))
            return event
        return perf_counter()

    def _elapsed_time(self, start, end):
        return start.elapsed_time(end) / 1000.0 if self.device.type == "cuda" else end - start

    def _actor_update(self, s, ctrl, context, elapsed, leg_history, arm_history, schedule):
        rollout_start = self._mark()
        horizon = int(self.cfg.bptt.horizon)
        gamma = self.cfg.bptt.gamma
        history = leg_history, arm_history
        states, controllers, plans = [s], [ctrl], []
        beta = self.cfg.cooperation.beta
        for command in schedule[:-1].unbind(0):
            s, ctrl, history, plan = self.imag_step(s, ctrl, context, command, history)
            states.append(s)
            controllers.append(ctrl)
            plans.append(plan)

        states = torch.stack(states)
        controllers = torch.stack(controllers)
        plans = torch.stack(plans)
        steps = torch.arange(horizon, device=self.device).unsqueeze(-1)
        elapsed_batch = elapsed + steps
        leg, arm, probability, ee = self.imag_rewards(
            states[:-1], states[1:], schedule[:-1], plans,
            controllers[:-1], controllers[1:], elapsed_batch,
        )
        rewards = {"leg": leg + beta * arm, "arm": arm + beta * leg}
        alive = survival_prefix(probability) if self.cuda_graph else (1 - probability).cumprod(dim=0)
        survival = alive[-1]
        continuation = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
        discount = gamma ** steps.to(leg.dtype)
        returns = {
            name: (discount * continuation * reward).sum(dim=0)
            for name, reward in rewards.items()
        }

        with torch.no_grad():
            first_ee = self.task.ee(states[0])
            critic_ee = tuple(
                torch.cat((first.unsqueeze(0), predicted[:-1]), dim=0)
                for first, predicted in zip(first_ee, ee, strict=True)
            )
            critic_command = torch.cat((schedule[:-1, ..., :3], plans, schedule[:-1, ..., 5:]), -1)
            obs = self.critic_obs(
                states[:-1], controllers[:-1], critic_command,
                context.expand(horizon, -1, -1), elapsed_batch, critic_ee,
            )
        final_command = schedule[-1]
        _, final_plan, _, _ = self.policy(
            s[..., self.layout.q], s[..., self.layout.dq], s[..., QUAT], ctrl[..., :self.layout.joint_count], final_command, history
        )
        final_command = torch.cat((final_command[..., :3], final_plan, final_command[..., 5:]), -1)
        last = self.critic_obs(
            s, ctrl, final_command, context, elapsed + horizon, tuple(value[-1] for value in ee)
        )
        logs = {
            "Imagined/survival": survival.detach().mean(),
            **{f"Imagined/reward_{name}": rewards[name].detach().mean() for name in self.names},
        }
        actor_start = self._mark()
        backward_marks = {}
        for index, name in enumerate(self.names):
            key = f"{name}_actor"
            value = run_mlp(self.critics[name], last).squeeze(-1)
            loss = -(returns[name] + gamma**horizon * survival * value).mean()
            # autograd traverses both policies, but only the requested policy
            # receives this objective's gradient. Do both before either step.
            params = tuple(self.modules[key].parameters())
            backward_start = self._mark()
            grad = torch.autograd.grad(loss, params, retain_graph=index < len(self.names) - 1)
            backward_marks[name] = backward_start, self._mark()
            opt = self.optimizers[key]
            opt.zero_grad(set_to_none=True)
            for param, derivative in zip(params, grad, strict=True):
                param.grad = derivative
            logs[f"Loss/{key}"] = loss.detach()
            norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=not self.cuda_graph)
            logs[f"Policy/{name}_grad_norm"] = norm
            self._check_gradient(norm)
            nn.utils.clip_grad_value_(params, 0.1)
        for name in self.names:
            self._optimizer_step(f"{name}_actor")
        return (
            logs,
            (obs, last.detach(), probability.detach(), *(rewards[name].detach() for name in self.names)),
            (rollout_start, actor_start, self._mark(), backward_marks),
        )

    def _critic_update(self, obs, last, probability, *rewards):
        gamma, lam = self.cfg.bptt.gamma, self.cfg.bptt.lam
        logs = {}
        for name, reward in zip(self.names, rewards, strict=True):
            critic = self.critics[name]
            with torch.no_grad():
                values = run_mlp(critic, obs).squeeze(-1)
                value_targets = soft_gae(
                    values,
                    run_mlp(critic, last).squeeze(-1),
                    reward,
                    probability,
                    gamma,
                    lam,
                )
            flat_obs, flat_target = obs.flatten(0, 1), value_targets.flatten()
            losses = []
            for _ in range(self.cfg.bptt.critic_epochs):
                for ix in torch.randperm(len(flat_obs), device=obs.device).chunk(4):
                    value = run_mlp(critic, flat_obs[ix]).squeeze(-1)
                    loss = (value - flat_target[ix]).square().mean()
                    self.optimize(f"{name}_critic", loss)
                    losses.append(loss.detach())
            logs[f"Loss/{name}_critic"] = torch.stack(losses).mean()
        return logs

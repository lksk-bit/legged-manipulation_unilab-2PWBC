"""Snapshot the existing Manager-Based task and replay its exogenous command clocks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from unilab.managers.rng import ManagerRng

from legged_manipulation_unilab.sim_backends import DEVICE_BACKENDS
from legged_manipulation_unilab.tasks.go2_arm.manager_env import (
    _ARM_TOUCH_SENSORS,
    _LEG_COLLISION_SENSOR_GROUPS,
    Go2ArmManipLocoCommand,
    _command,
)

from .geometry import heading

# Root pose and world twist have the same packing for both robots.
POS, QUAT, LIN, ANG = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13)


class StateLayout:
    def __init__(self, joint_count):
        self.joint_count = joint_count
        self.wheels = slice(12, joint_count - 6)
        self.q = slice(13, 13 + joint_count)
        self.dq = slice(self.q.stop, self.q.stop + joint_count)
        self.force = slice(self.dq.stop, self.dq.stop + 12)
        self.foot_vel = slice(self.force.stop, self.force.stop + 12)
        self.torque = slice(self.foot_vel.stop, self.foot_vel.stop + joint_count)
        self.collision = slice(self.torque.stop, self.torque.stop + 8)
        self.touch = slice(self.collision.stop, self.collision.stop + len(_ARM_TOUCH_SENSORS))
        self.state_dim = self.touch.stop
        self.control_widths = (joint_count,) * 5 + (2, 1, 1)


# Keep the existing Go2 layout available to its callers.
_GO2 = StateLayout(18)
Q, DQ = _GO2.q, _GO2.dq
FORCE, FOOT_VEL, TORQUE, COLLISION, TOUCH = (
    _GO2.force, _GO2.foot_vel, _GO2.torque, _GO2.collision, _GO2.touch
)
STATE_DIM = _GO2.state_dim
CONTROL_WIDTHS = _GO2.control_widths

COMMAND_FIELDS = (
    "vel_command_b",
    "pitch_roll",
    "phase",
    "feet_phase",
    "curr_ee_goal_cart",
    "curr_ee_goal_sphere",
    "ee_goal_orn_euler",
    "ee_goal_orn_quat",
    "_ee_start_sphere",
    "_ee_goal_sphere",
    "_arm_goal_timer",
    "_traj_steps",
    "_traj_total_steps",
    "time_left",
)


class TaskBridge:
    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.command = _command(env)
        self.command_dim = 11 + self.command.feet_phase.shape[-1]
        self.command_fields = tuple(
            name for name in COMMAND_FIELDS if getattr(self.command, name) is not None
        )
        self.action = env.action_manager.get_term("joint_pos")
        self.device_resident = env.backend.backend_type in DEVICE_BACKENDS
        cfg = env.cfg
        self.layout = StateLayout(len(self.robot.joint_names))
        self.force = env.bind_task_sensors(tuple(cfg.sensor.feet_force))
        self.foot_vel = env.bind_task_sensors(
            tuple(n.replace("_pos", "_global_linvel") for n in cfg.sensor.feet_pos)
        )
        self.torque = env.bind_task_sensors(
            tuple(f"{n}_torque" for n in self.robot.joint_names)
        )
        self.touch = env.bind_task_sensors(_ARM_TOUCH_SENSORS)
        collision_groups = cfg.sensor.leg_collision_groups or _LEG_COLLISION_SENSOR_GROUPS
        self.collision_groups = collision_groups
        self.collision = env.bind_task_sensors(tuple(n for group in collision_groups for n in group))
        offsets = np.cumsum([0, *(len(group) for group in collision_groups)])
        self.collision_slices = tuple(slice(start, end) for start, end in zip(offsets[:-1], offsets[1:], strict=True))
        backend = env._backend
        self.root_id = int(backend.get_body_ids((cfg.asset.base_name,))[0])
        self.geom_ids = [
            list(backend.get_geom_names()).index(name)
            for name in (cfg.asset.ground, *cfg.asset.feet_geom_names)
        ]
        if not self.device_resident or backend.backend_type == "mjwarp":
            self.dof_ids = backend.get_joint_dof_indices(self.robot.joint_names)
        if backend.backend_type in {"motrix", "motrix_gpu"}:
            self._init_motrix_context()
        else:
            self.body_ids = backend.get_body_subtree_ids(self.root_id)
            kp, kd = backend.get_actuator_gains()
            self.context_defaults = {
                "geom_friction": backend.get_geom_friction(),
                "body_mass": backend.get_body_mass(),
                "body_ipos": backend.get_body_ipos(),
                "dof_armature": backend.get_dof_armature(),
                "kp": kp,
                "kd": kd,
            }

    def _init_motrix_context(self):
        import mujoco

        backend = self.env.backend
        model_file = Path(self.env._generated_scene.name) / Path(self.env.cfg.scene.model_file).name
        model = mujoco.MjModel.from_xml_path(str(model_file))
        root = model.body(self.env.cfg.asset.base_name).id
        body_ids = [i for i in range(model.nbody) if model.body_rootid[i] == root]
        bodies = tuple(model.body(i).name for i in body_ids)
        self.body_ids = backend.get_body_ids(bodies)
        dofs = [int(model.joint(name).dofadr[0]) for name in self.robot.joint_names]
        asset = self.env.cfg.asset
        geom_ids = [model.geom(name).id for name in (asset.ground, *asset.feet_geom_names)]
        self.motrix_defaults = {
            "geom_friction": model.geom_friction[geom_ids, 0].astype(np.float32),
            "body_mass": model.body_mass[body_ids].astype(np.float32),
            "dof_armature": model.dof_armature[dofs].astype(np.float32),
            "body_ipos": model.body_ipos[root].astype(np.float32),
            "kp": model.actuator_gainprm[:, 0].astype(np.float32),
            "kd": -model.actuator_biasprm[:, 2].astype(np.float32),
        }
        self.motrix_reset_terms = backend.get_dr_capabilities().supported_reset_terms
        if self.device_resident:
            self.motrix_defaults = {
                name: torch.as_tensor(value, device=self.env.device).expand(self.env.num_envs, -1)
                for name, value in self.motrix_defaults.items()
            }
            self.motrix_colliders = torch.tensor(
                [backend._geom_collider_indices[geom][0] for geom in self.geom_ids], device=self.env.device,
            )

    def state(self):
        if self.device_resident:
            return self._state_tensor()
        collision = self.collision.read() > 0
        groups = [collision[:, columns] for columns in self.collision_slices]
        contacts = np.column_stack(
            [flag for group in groups for flag in (group[:, 0], group[:, 1:].any(-1))]
        )
        # A heading-invariant dynamics input cannot identify world-frame
        # tangential foot velocity. Keep its supervised target invariant too.
        yaw = self.env.robot_state.heading_w[:, None]
        cos, sin = np.cos(yaw), np.sin(yaw)
        velocity = self.foot_vel.read().reshape(self.env.num_envs, 4, 3)
        vx, vy, vz = velocity.transpose(2, 0, 1)
        foot_velocity = np.stack((cos * vx + sin * vy, -sin * vx + cos * vy, vz), axis=-1)
        return np.concatenate(
            (
                self.env.export_world_model_state(),
                self.force.read(),
                foot_velocity.reshape(self.env.num_envs, 12),
                self.torque.read(),
                contacts,
                self.touch.read(),
            ),
            axis=-1,
            dtype=np.float32,
        )

    def _tensor_sensors(self, names):
        return tuple(self.env.task_sensor_view(name) for name in names)

    def _state_tensor(self):
        data = self.env.robot_state
        pos, quat, lin, ang = self._tensor_sensors(data.root.names)
        joints = data.joints()
        force = self._tensor_sensors(self.force.names)
        vel = torch.stack(self._tensor_sensors(self.foot_vel.names), dim=1)
        yaw = heading(quat).unsqueeze(-1)
        cos, sin = yaw.cos(), yaw.sin()
        vx, vy, vz = vel.unbind(-1)
        vel = torch.stack((cos * vx + sin * vy, -sin * vx + cos * vy, vz), -1)
        contacts = []
        for group in self.collision_groups:
            thigh, *calf = self._tensor_sensors(group)
            contacts.extend((thigh > 0, (torch.cat(calf, -1) > 0).any(-1, keepdim=True)))
        return torch.cat(
            (pos, quat, lin, ang, joints.joint_pos, joints.joint_vel, *force, vel.flatten(1),
             *self._tensor_sensors(self.torque.names), *contacts,
             *self._tensor_sensors(self.touch.names)),
            dim=-1,
        )

    def context(self):
        if self.env.backend.backend_type in {"motrix", "motrix_gpu"}:
            return self._motrix_context()
        if self.device_resident:
            return self._mjwarp_context()
        fields = {}
        for name, default in self.context_defaults.items():
            # The materialized MuJoCo pool reports the live per-env values.
            values = self.env._backend.get_reset_term_default(name)
            if values.shape == default.shape:
                values = np.broadcast_to(values, (self.env.num_envs, *values.shape))
            fields[name] = values
        return np.column_stack(
            (
                fields["geom_friction"][:, self.geom_ids, 0],
                fields["body_mass"][:, self.body_ids],
                fields["dof_armature"][:, self.dof_ids],
                fields["body_ipos"][:, self.root_id],
                fields["kp"],
                fields["kd"],
            )
        ).astype(np.float32)

    def _motrix_context(self):
        backend = self.env.backend
        n = self.env.num_envs

        if self.device_resident:
            # These are the committed Motrix override tensors used by the
            # backend's public host getter. Keep reset context on CUDA too.
            fields = self.motrix_defaults.copy()
            views = backend._override_views
            if "geom_friction" in self.motrix_reset_terms:
                fields["geom_friction"] = views["collider_friction"][:, self.motrix_colliders, 0]
            if "body_mass" in self.motrix_reset_terms:
                fields["body_mass"] = views["apparent_link_mass"][:, self.body_ids]
            if "body_ipos" in self.motrix_reset_terms:
                fields["body_ipos"] = views["apparent_link_com"][:, self.root_id]
            for name in ("kp", "kd"):
                values = torch.zeros_like(fields[name])
                values[:, backend._gain_columns] = backend._gain_views[name][:, backend._gain_slots]
                fields[name] = values
            return torch.cat(tuple(fields.values()), dim=-1)

        def read(name, ndim, select):
            if name not in self.motrix_reset_terms:
                return np.broadcast_to(self.motrix_defaults[name], (n, self.motrix_defaults[name].size))
            values = np.asarray(backend.get_reset_term_default(name))
            if values.ndim == ndim:
                values = np.broadcast_to(values, (n, *values.shape))
            return select(values)

        return np.column_stack((
            read("geom_friction", 2, lambda x: x[:, self.geom_ids, 0]),
            read("body_mass", 1, lambda x: x[:, self.body_ids]),
            read("dof_armature", 1, lambda x: x[:, self.dof_ids]),
            read("body_ipos", 2, lambda x: x[:, self.root_id]),
            read("kp", 1, lambda x: x),
            read("kd", 1, lambda x: x),
        )).astype(np.float32, copy=False)

    def _mjwarp_context(self):
        # UniSim 2.9.0's get_reset_term_default reports immutable defaults for
        # MJWarp. Read the committed Warp fields so replay sees the sampled DR.
        read = self.env.backend._model_torch_view
        return torch.cat((
            read("geom_friction")[:, self.geom_ids, 0],
            read("body_mass")[:, self.body_ids],
            read("dof_armature")[:, self.dof_ids],
            read("body_ipos")[:, self.root_id],
            read("actuator_gainprm")[..., 0],
            -read("actuator_biasprm")[..., 2],
        ), dim=-1)

    def command_state(self):
        fields = [getattr(self.command, k) for k in self.command_fields[:-1]]
        time_left = self.command.time_left[:, None]
        if isinstance(fields[0], torch.Tensor):
            return torch.cat([*(field.reshape(self.env.num_envs, -1) for field in fields), time_left], -1)
        packed = np.column_stack(fields).astype(np.float32)
        if self.device_resident:
            return torch.cat((torch.as_tensor(packed, device=self.env.device), time_left), -1)
        return np.column_stack((packed, time_left.cpu().numpy()))

    def command_schedule(self, snapshots, steps, rng):
        """Fork the actual task command term, without a simulator or future states."""
        # The offline scheduler uses the NumPy clocks with the saved state.
        # Only time_left is a Torch buffer in that representation.
        command = object.__new__(Go2ArmManipLocoCommand)
        command.__dict__.update(vars(self.command))
        command._rng = ManagerRng(device="cpu").manual_seed(int(rng.integers(0, 2**63)))
        command._env = SimpleNamespace(rng=command._rng, num_envs=len(snapshots))
        command._episode_steps = np.zeros(len(snapshots), dtype=np.int32)
        command.command_counter = torch.zeros(len(snapshots), dtype=torch.int64)
        command.last_step_timing_ms = {}
        cursor = 0
        for k in self.command_fields:
            src = getattr(self.command, k)
            width = src.shape[1] if src.ndim == 2 else 1
            values = snapshots[:, cursor : cursor + width].reshape((len(snapshots), *src.shape[1:]))
            if k == "time_left":
                values = torch.from_numpy(values.copy()).to(dtype=src.dtype, device="cpu")
            else:
                dtype = torch.empty((), dtype=src.dtype, device="cpu").numpy().dtype if isinstance(src, torch.Tensor) else src.dtype
                values = values.astype(dtype, copy=True)
            setattr(command, k, values)
            cursor += width
        result = []
        for index in range(steps):
            if index:
                command.compute(self.env.step_dt)
            result.append(command.policy_command())
        return np.stack(result)

    def current_command(self):
        return self.command.policy_command()

    def controller(self):
        a = self.action
        if self.device_resident:
            return torch.cat((
                self.env.action_manager.action, self.env.action_manager.prev_action,
                a._target, a._unclipped_target, a._previous_unclipped_target,
                torch.as_tensor(self.command.plan_raw, device=self.env.device),
                a.action_delayed[:, None], a._has_previous_leg_target[:, None],
            ), dim=-1)
        return np.concatenate(
            (
                self.env.action_manager.action.cpu().numpy(),
                self.env.action_manager.prev_action.cpu().numpy(),
                a._target,
                a._unclipped_target,
                a._previous_unclipped_target,
                self.command.plan_raw,
                a.action_delayed[:, None],
                a._has_previous_leg_target[:, None],
            ),
            axis=-1,
            dtype=np.float32,
        )

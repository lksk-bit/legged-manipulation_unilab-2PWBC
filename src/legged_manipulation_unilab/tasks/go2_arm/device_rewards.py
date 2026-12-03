"""Real Go2 and L1-W rewards from the current simulator tensors."""

import torch
from unilab.base.reset_selection import ResetSelection

from legged_manipulation_unilab.algos.sharedwm.cuda_graph import CudaGraph
from legged_manipulation_unilab.algos.sharedwm.geometry import (
    desired_up,
    heading,
    inverse,
    rotate,
    tool_angles,
    unit,
    yaw_quat,
)
from legged_manipulation_unilab.tasks.geometry import cartesian_to_spherical
from legged_manipulation_unilab.tasks.go2_arm.manager_env import (
    _ARM_TOUCH_SENSORS,
    _LEG_COLLISION_SENSOR_GROUPS,
    _UPVECTOR_SENSOR,
    _YAW_FRAME_REWARDS,
    ManipLocoReward,
)
from legged_manipulation_unilab.tasks.l1_w_arm.rewards import ACTUATOR_TO_SENSOR, WHEEL_Y

_EFFORT = {"torques": slice(None), "energy": slice(None), "loco_energy": slice(12), "arm_energy": slice(-6, None)}
_EE = {"arm_manip_commands_tracking_combine", "object_distance", "object_distance_l2"}
_FOOT_FORCE = {"contact", "feet_slip", "feet_air_time", "foot_drag", "tracking_contacts_shaped_force", "wheel_roll"}
_FOOT_POS = {"swing_feet_z", "feet_clearance_cmd_linear", "foot_drag", "raibert_heuristic"}
_FOOT_VEL = {"tracking_contacts_shaped_vel", "feet_slip"}


class DeviceRewards:
    """Share sensor reads and finite differences across the configured terms."""

    def __init__(self, env, command):
        self.env, self.command = env, command
        self.use_cuda_graph = False
        self.graph = None
        self.active = frozenset()
        self.task = env.cfg
        self.cfg = self.task.reward_parameters
        self.action_term = env.action_manager.get_term("joint_pos")
        self.default = env.robot_state.entity.data.default_joint_pos(env.device)
        self.previous_velocity = env.robot_state.joints().joint_vel.clone()
        self.previous_contact = torch.zeros(
            (env.num_envs, len(self.task.sensor.feet_force)), device=env.device, dtype=torch.bool
        )
        self.leg_weights = self.default.new_tensor([1.0, 1.0, 0.1] * 4)
        self.lpy_range = self.default.new_tensor(self.cfg.manip_lpy_range)
        self.rpy_range = self.default.new_tensor(self.cfg.manip_rpy_range)
        self.radius = self.task.asset.wheel_radius
        self.has_wheels = bool(self.task.asset.wheel_joint_names)
        self.wheels = slice(12, self.default.shape[-1] - 6)
        if self.has_wheels:
            self.wheel_y = self.default.new_tensor(WHEEL_Y)
            self.wheel_axes = tuple(f"{foot}_axis" for foot in self.task.asset.feet_geom_names)
            self.wheel_foot_order = torch.tensor([
                12 + self.task.asset.wheel_joint_names.index(f"{foot}_JOINT")
                for foot in self.task.asset.feet_geom_names
            ], device=env.device)
            self.actuator_to_sensor = torch.tensor(ACTUATOR_TO_SENSOR, device=env.device)
            self.wheel_offset = self.default.new_tensor((0.0, 0.0, -self.radius))
        else:
            self.raibert_centers = self.default.new_tensor(self.task.asset.raibert_centers)
            self.raibert_yaw_sign = self.default.new_tensor((1.0, 1.0, -1.0, -1.0))

        self.foot_velocity_names = tuple(
            name.replace("_pos", "_global_linvel") for name in self.task.sensor.feet_pos
        )
        self.torque_names = tuple(f"{name}_torque" for name in env.scene["robot"].joint_names)
        self.collision_groups = self.task.sensor.leg_collision_groups or _LEG_COLLISION_SENSOR_GROUPS
        self.limit_joints = tuple(range(12))
        self.limit_joints += tuple(range(self.default.shape[-1] - 6, self.default.shape[-1]))
        limits = env.robot_state.entity.data.soft_joint_pos_limits(env.device)[self.limit_joints, :]
        midpoint = limits.mean(-1)
        half_range = (limits[:, 1] - limits[:, 0]) * (0.5 * self.cfg.soft_dof_pos_limit)
        home = self.default[:, self.limit_joints]
        self.lower = torch.minimum(midpoint - half_range, home)
        self.upper = torch.maximum(midpoint + half_range, home)
        self.limit_indices = torch.tensor(self.limit_joints, device=env.device)

    def reset(self, env_ids=None):
        if isinstance(env_ids, ResetSelection):
            mask = env_ids.mask[:, None]
            self.previous_velocity.copy_(torch.where(mask, self.env.robot_state.joints().joint_vel,
                                                     self.previous_velocity))
            self.previous_contact.masked_fill_(mask, False)
            return
        ids = slice(None) if env_ids is None else env_ids
        self.previous_velocity[ids] = self.env.robot_state.joints().joint_vel[ids]
        self.previous_contact[ids] = False

    def _sensor(self, name):
        return self.env.task_sensor_view(name)

    def _names(self, active):
        data = self.task.sensor
        names = [
            *self.env.robot_state.root.names[:2],
            data.local_linvel, data.gyro, _UPVECTOR_SENSOR,
        ]
        if active & _FOOT_FORCE:
            names.extend(data.feet_force)
        if active & _FOOT_POS:
            names.extend(data.feet_pos)
        if active & _FOOT_VEL:
            names.extend(self.foot_velocity_names)
        if "feet_slip" in active and self.has_wheels:
            names.extend(self.wheel_axes)
        if active & _EFFORT.keys():
            names.extend(self.torque_names)
        if "collision" in active:
            names.extend(name for group in self.collision_groups for name in group)
        if "arm_collision" in active:
            names.extend(_ARM_TOUCH_SENSORS)
        if active & _EE:
            names.extend(self.command._tcp_view.names)
        return tuple(dict.fromkeys(names))

    def compute(self):
        env = self.env
        manager = env.reward_manager
        active = frozenset(
            term.params["name"] for name in manager.active_terms
            if (term := manager.get_term_cfg(name)).weight != 0 and isinstance(term.func, ManipLocoReward)
        )
        if active != self.active or not hasattr(self, "sensor_names"):
            self.active = active
            self.sensor_names = self._names(active)
            if self.use_cuda_graph:
                self.graph = CudaGraph(self._evaluate_packet, env.device)
                env.collection_cuda_graphs["reward"] = self.graph
        joints = env.robot_state.joints()
        # Backend reads may publish tracked transforms or compact contacts.
        # Finish that work before replaying the fixed-shape reward equations.
        tensors = (joints.joint_pos, joints.joint_vel, *(self._sensor(name) for name in self.sensor_names))
        if self.graph is None:
            return self._evaluate(*tensors)
        if self.graph.stream is None:
            self.packet_widths = tuple(value.shape[-1] for value in tensors)
        return self.graph(torch.cat(tensors, dim=-1))

    def _evaluate_packet(self, packet):
        return self._evaluate(*packet.split(self.packet_widths, dim=-1))

    def _evaluate(self, q, dq, *tensors):
        env, cmd, cfg, active = self.env, self.command, self.cfg, self.active
        sensor = dict(zip(self.sensor_names, tensors, strict=True)).__getitem__
        root, quat, linvel, gyro, up_sensor, *_ = tensors
        vel = cmd.vel_command_b
        delta_q = q - self.default
        actions = env.action_manager
        action_delta = actions.action - actions.prev_action
        terms = {
            "tracking_lin_vel": (-(linvel[:, :2] - vel[:, :2]).square().sum(-1) / cfg.tracking_sigma).exp(),
            "tracking_ang_vel": (-(gyro[:, 2] - vel[:, 2]).square() / cfg.tracking_sigma).exp(),
            "lin_vel_z": linvel[:, 2].square(),
            "ang_vel_xy": gyro[:, :2].square().sum(-1),
            "roll": up_sensor[:, 0].square(),
            "base_height": (root[:, 2] - cfg.base_height_target).square(),
            "similar_to_default": delta_q.abs().sum(-1),
            "leg_pose": (delta_q[:, :12].square() * self.leg_weights).sum(-1),
            "action_rate": action_delta[:, :12].square().sum(-1),
            "orientation": up_sensor[:, :2].square().sum(-1),
            "dof_vel": dq[:, :12].square().sum(-1),
            "arm_dof_vel": dq[:, -6:].square().sum(-1),
            "arm_action_rate": action_delta[:, -6:].square().sum(-1),
        }
        if "tracking_lin_vel" in active:
            cmd.record_tracking(terms["tracking_lin_vel"])
        if "mirrorup" in active:
            fl, fr, rear_1, rear_2 = q[:, :12].split(3, -1)
            rr, rl = (rear_1, rear_2) if self.has_wheels else (rear_2, rear_1)
            error = (fl - rr).square().sum(-1) + (fr - rl).square().sum(-1)
            terms["mirrorup"] = 0.5 * error * up_sensor[:, 2].clamp(0, 1)
        if "dof_pos_limits" in active:
            limited_q = q.index_select(-1, self.limit_indices)
            terms["dof_pos_limits"] = ((self.lower - limited_q).relu() + (limited_q - self.upper).relu()).sum(-1)
        if active & {"stand_still", "stand_action_rate"}:
            still = ~cmd._command_is_moving(vel)
            terms["stand_still"] = still * delta_q[:, :12].abs().sum(-1)
            terms["stand_action_rate"] = still * terms["action_rate"]
        if "hip_action_l2" in active:
            terms["hip_action_l2"] = actions.action[:, :12:3].square().sum(-1)

        action_term = self.action_term
        if active & {"action_smoothness_1", "action_smoothness_2"}:
            target = action_term._unclipped_target[:, :12]
            previous = action_term._previous_unclipped_target[:, :12]
            prev_valid = actions.prev_action[:, :12] != 0
            if "action_smoothness_1" in active:
                terms["action_smoothness_1"] = ((target - previous).square() * prev_valid).sum(-1)
            if "action_smoothness_2" in active:
                delta = target - 2 * previous + action_term._last_last_unclipped_target[:, :12]
                valid = prev_valid & (actions.prev_prev_action[:, :12] != 0)
                terms["action_smoothness_2"] = (delta.square() * valid).sum(-1)
        if "arm_action_smoothness_1" in active:
            target, previous = action_term._target[:, -6:], action_term._previous_target[:, -6:]
            terms["arm_action_smoothness_1"] = (target - previous).square().sum(-1) * (previous != 0).any(-1)

        if active & _EFFORT.keys():
            torque = torch.cat([sensor(name) for name in self.torque_names], -1)
            power = torque * dq
            for name in active & _EFFORT.keys():
                value = torque if name == "torques" else power
                terms[name] = value[:, _EFFORT[name]].square().sum(-1)
        if active & {"dof_acc", "arm_dof_acc", "joint_dof_acc", "wheel_dof_acc"}:
            acceleration = ((dq - self.previous_velocity) / env.step_dt).square()
            self.previous_velocity.copy_(dq)
            terms["dof_acc"] = acceleration[:, :12].sum(-1)
            terms["arm_dof_acc"] = acceleration[:, -6:].sum(-1)
            if self.has_wheels:
                terms["wheel_dof_acc"] = acceleration[:, self.wheels].sum(-1)
                terms["joint_dof_acc"] = terms["dof_acc"] + terms["arm_dof_acc"]
        if self.has_wheels:
            terms["joint_action_rate"] = terms["action_rate"] + terms["arm_action_rate"]
            terms["wheel_action_rate"] = action_delta[:, self.wheels].square().sum(-1)
            terms["wheel_stand_still"] = (vel.abs() <= 0.01).all(-1) * dq[:, self.wheels].square().sum(-1)

        if "collision" in active:
            hit = []
            for thigh, *calf in self.collision_groups:
                hit.append(sensor(thigh)[:, 0] > 0)
                hit.append((torch.cat([sensor(name) for name in calf], -1) > 0).any(-1))
            terms["collision"] = torch.stack(hit, -1).sum(-1).float()
        if "arm_collision" in active:
            terms["arm_collision"] = torch.cat([sensor(name) for name in _ARM_TOUCH_SENSORS], -1).sum(-1)

        if active & {"orientation_control", "orientation_heuristic"}:
            up = rotate(inverse(quat), unit(quat, 2))
            terms["orientation_control"] = (up[:, :2] - desired_up(cmd.pitch_roll)[:, :2]).square().sum(-1)
            if "orientation_heuristic" in active:
                pitch = torch.atan2(-up[:, 0], up[:, 1:].norm(dim=-1))
                dz = cmd.curr_ee_goal_cart[:, 2] + cmd.reference_height - root[:, 2]
                terms["orientation_heuristic"] = torch.where(
                    dz < -.1, (pitch - .4).square(), torch.where(dz > .4, (pitch + .3).square(), 0.)
                )
        if "arm_control_limits" in active:
            terms["arm_control_limits"] = (cmd.plan_raw.abs() - .4).relu().sum(-1)
        if "arm_control_smoothness_1" in active:
            terms["arm_control_smoothness_1"] = (
                (cmd.plan_raw - cmd.previous_plan_raw).square() * (cmd.previous_plan_raw != 0)
            ).sum(-1)
        if active & _EE:
            pos, rotation = cmd._ee_yaw_pose_from_body(root, quat, *(sensor(name) for name in cmd._tcp_view.names))
            if "arm_manip_commands_tracking_combine" in active:
                lpy = cartesian_to_spherical(pos) - cartesian_to_spherical(cmd.curr_ee_goal_cart)
                angles = tool_angles(rotation) - cmd.goal_tool_angles()
                lpy = torch.cat((lpy[:, :1], torch.atan2(lpy[:, 1:].sin(), lpy[:, 1:].cos())), -1)
                angles = torch.atan2(angles.sin(), angles.cos())
                terms["arm_manip_commands_tracking_combine"] = (
                    -cfg.manip_weight_lpy * (lpy.abs() / self.lpy_range).sum(-1)
                    -cfg.manip_weight_rpy * (angles.abs() / self.rpy_range).sum(-1)
                ).exp()
            distance = (pos - cmd.curr_ee_goal_cart).square().sum(-1)
            terms["object_distance"] = (-distance / cfg.object_sigma).exp()
            terms["object_distance_l2"] = distance

        self._feet(terms, active, root, quat, dq, sensor)
        gated = (active & cfg.attitude_penalty_min_ratios.keys()) - _YAW_FRAME_REWARDS
        if gated:
            pitch, roll = cmd.pitch_roll.unbind(-1)
            attenuation = (-(pitch / cfg.pitch_penalty_sigma).square() - (roll / cfg.roll_penalty_sigma).square()).exp()
            for name in gated:
                minimum = cfg.attitude_penalty_min_ratios[name]
                terms[name] = terms[name] * (minimum + (1 - minimum) * attenuation)
        return terms

    def _feet(self, terms, active, root, quat, dq, sensor):
        cfg, data = self.cfg, self.task.sensor

        def stack(names):
            return torch.stack([sensor(name) for name in names], dim=1)

        force = stack(data.feet_force) if active & _FOOT_FORCE else None
        force_sq = force.square().sum(-1) if force is not None else None
        pos = stack(data.feet_pos) if active & _FOOT_POS else None
        velocity = stack(self.foot_velocity_names) if active & _FOOT_VEL else None
        if "feet_slip" in active:
            if self.has_wheels:
                spin = stack(self.wheel_axes) * dq.index_select(-1, self.wheel_foot_order)[:, :, None]
                velocity = velocity + torch.linalg.cross(spin, self.wheel_offset.expand_as(spin))
            contact = force_sq > 1.0
            terms["feet_slip"] = ((contact | self.previous_contact) * velocity[..., :2].square().sum(-1)).sum(-1)
            self.previous_contact.copy_(contact)
        if "foot_drag" in active:
            terms["foot_drag"] = ((cfg.target_foot_height / 2 - pos[..., 2]).relu().square() * (force_sq < .25)).sum(-1)
        if self.has_wheels:
            self._wheel_contacts(terms, active, force, pos, dq)
        else:
            self._gait_contacts(terms, active, force_sq, pos, velocity, root, quat)

    def _wheel_contacts(self, terms, active, force, pos, dq):
        cfg, cmd = self.cfg, self.command
        if not active & {"swing_feet_z", "contact", "wheel_roll"}:
            return
        if cmd.phase is None:
            swing = torch.zeros_like(dq[:, self.wheels])
        else:
            gait = cmd._gait_is_active(cmd.vel_command_b)
            swing = ((cmd.feet_phase - .6) / cfg.phase_transition_width).sigmoid() * gait[:, None]
        if "swing_feet_z" in active:
            error = (pos[..., 2] - cfg.target_foot_height).square()
            terms["swing_feet_z"] = ((-error / cfg.swing_reward_sigma).exp() * swing).mean(-1)
        if active & {"contact", "wheel_roll"}:
            contact = force[..., 2] > .1
            if "contact" in active:
                terms["contact"] = (contact * (1 - swing) + (~contact) * swing).mean(-1)
            if "wheel_roll" in active:
                vx, _, wz = cmd.vel_command_b.unbind(-1)
                rolling = (vx.abs() > .01) | (wz.abs() > .01)
                target = (vx[:, None] - wz[:, None] * self.wheel_y) / self.radius
                error = ((dq[:, self.wheels] - target) / 10).abs()
                huber = torch.where(error < 1, .5 * error.square(), error - .5)
                support = (contact * (1 - swing)).index_select(-1, self.actuator_to_sensor)
                total = support.sum(-1)
                loss = ((huber * support).sum(-1) / total.clamp_min(1)).clamp_max(1)
                terms["wheel_roll"] = torch.where(rolling, (1 - loss) * total.clamp_max(1), 0.)

    def _gait_contacts(self, terms, active, force_sq, pos, velocity, root, quat):
        cfg, cmd = self.cfg, self.command
        phase = cmd.feet_phase
        if active & {"feet_air_time", "contact", "swing_feet_z"}:
            swing = phase >= .6
            if "feet_air_time" in active:
                terms["feet_air_time"] = (swing & (force_sq <= .01)).float().mean(-1)
            if "contact" in active:
                stance = (~swing) | (cmd.gait_frequency < 1.e-8)
                terms["contact"] = ((force_sq > .01) == stance).float().mean(-1)
            if "swing_feet_z" in active:
                terms["swing_feet_z"] = ((-(pos[..., 2] - cfg.target_foot_height).square() / .01).exp() * swing).mean(-1)
        if active & {"tracking_contacts_shaped_force", "tracking_contacts_shaped_vel", "feet_clearance_cmd_linear"}:
            stance = cmd.desired_contact(cfg.kappa_gait_probs)
            if "tracking_contacts_shaped_force" in active:
                terms["tracking_contacts_shaped_force"] = -((1 - stance) * (1 - (-force_sq / cfg.gait_force_sigma).exp())).mean(-1)
            if "tracking_contacts_shaped_vel" in active:
                speed_sq = velocity.square().sum(-1)
                terms["tracking_contacts_shaped_vel"] = -(stance * (1 - (-speed_sq / cfg.gait_vel_sigma).exp())).mean(-1)
            if "feet_clearance_cmd_linear" in active:
                swing_phase = 1 - (1 - (phase * 2 - 1).clamp(0, 1) * 2).abs()
                target = .04 * swing_phase + .02 + self.radius
                terms["feet_clearance_cmd_linear"] = ((target - pos[..., 2]).square() * (1 - stance)).sum(-1)
        if "raibert_heuristic" in active:
            yaw = inverse(yaw_quat(heading(quat)))[:, None, :]
            feet = rotate(yaw.expand(-1, pos.shape[1], -1), pos - root[:, None, :])
            phase_offset = (1 - 2 * phase).abs() - .5
            dx = phase_offset * cmd.vel_command_b[:, :1] * (.5 / 3)
            dy = phase_offset * cmd.vel_command_b[:, 2:3] * (.225 * .5 / 3) * self.raibert_yaw_sign
            target = self.raibert_centers + torch.stack((dx, dy), -1)
            terms["raibert_heuristic"] = (feet[..., :2] - target).square().sum((-1, -2))

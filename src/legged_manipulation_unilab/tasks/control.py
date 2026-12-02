"""Joint target mapping shared by GPU simulation and differentiable rollouts."""

import torch


def raw_joint_targets(
    executed, defaults, leg_scale, wheel_scale, arm_scale, previous, blend, smoothing,
):
    leg = defaults[..., :12] + leg_scale * executed[..., :12]
    leg = torch.where(blend, smoothing * previous[..., :12] + (1.0 - smoothing) * leg, leg)
    wheels = wheel_scale * executed[..., 12:-6]
    arm = defaults[..., -6:] + arm_scale * executed[..., -6:]
    return torch.cat((leg, wheels, arm), dim=-1)


def motion_thresholds(cfg):
    commands = cfg.command_config
    if cfg.asset.wheel_joint_names and commands.enable_gait_phase and commands.gait_frequency > 0:
        return tuple(min(0.1, x) for x in (
            commands.gait_x_threshold, commands.gait_lateral_threshold, commands.gait_yaw_threshold,
        ))
    return (0.1, 0.1, 0.1)

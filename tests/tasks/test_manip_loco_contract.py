"""Manager-Based contract tests for Go2ArmManipLoco."""

from __future__ import annotations

import importlib
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from legged_manipulation_unilab.assets import ASSETS_ROOT_PATH
from legged_manipulation_unilab.cli import compose_config
from legged_manipulation_unilab.training.wbc2p import _make_env as _make_wm_env

_GO2_ARM_MANIP_LOCO_MODULE = "legged_manipulation_unilab.tasks.go2_arm.manip_loco"
_REGISTRY_MODULE = "unilab.base.registry"


def _registry_module():
    return importlib.import_module(_REGISTRY_MODULE)


def _ensure_registered() -> None:
    registry = _registry_module()
    registry.ensure_registries(packages=["legged_manipulation_unilab.tasks"])
    if not registry.contains("Go2ArmManipLoco"):
        module = sys.modules.get(_GO2_ARM_MANIP_LOCO_MODULE)
        if module is None:
            importlib.import_module(_GO2_ARM_MANIP_LOCO_MODULE)
        else:
            importlib.reload(module)


def _reward_override(reward_names: tuple[str, ...] = ("tracking_lin_vel",)) -> dict:
    return {
        name: {
            "func": "legged_manipulation_unilab.tasks.go2_arm.manager_env.Go2ArmReward",
            "weight": 1.0,
            "params": {"name": name},
        }
        for name in reward_names
    }


_DISABLED_DOMAIN_RAND = {
    "randomize_base_mass": False,
    "randomize_body_mass": False,
    "random_com": False,
    "randomize_ground_friction": False,
    "randomize_dof_armature": False,
    "randomize_kp": False,
    "randomize_kd": False,
    "push_robots": False,
}


def _make_env(
    num_envs: int = 2,
    reward_names: tuple[str, ...] = ("tracking_lin_vel",),
    extra: dict | None = None,
):
    _ensure_registered()
    registry = _registry_module()
    env_cfg_override = {
        "rewards": _reward_override(reward_names),
        "reward_parameters": {"tracking_sigma": 0.25, "base_height_target": 0.3},
        "domain_rand": dict(_DISABLED_DOMAIN_RAND),
    }
    if extra:
        env_cfg_override.update(extra)
    return registry.make(
        "Go2ArmManipLoco",
        sim_backend="mujoco",
        num_envs=num_envs,
        env_cfg_override=env_cfg_override,
    )


def test_go2_arm_manip_loco_registered_manager_based():
    _ensure_registered()
    registry = _registry_module()
    assert registry.contains("Go2ArmManipLoco")
    meta = registry._envs["Go2ArmManipLoco"]
    assert meta.supports_sim_backend("mujoco")
    assert meta.supports_sim_backend("motrix")
    assert meta.supports_sim_backend("mtxwarp")
    assert registry.resolve_reward_override_field("Go2ArmManipLoco") == "rewards"


def test_go2_arm_config_uses_manager_terms():
    _ensure_registered()
    registry = _registry_module()
    cfg = registry.materialize_env_config("Go2ArmManipLoco")
    assert hasattr(cfg, "observations")
    assert hasattr(cfg, "actions")
    assert hasattr(cfg, "events")
    assert cfg.policy_observation_group == "actor"
    assert cfg.critic_observation_group == "critic"

    cfg.domain_rand = {"randomize_body_mass": True, "body_mass_multiplier_range": [0.9, 1.1]}
    body_names = cfg._build_events()["body_mass"].params["asset_cfg"].body_names
    assert "arm_base_on_go2" not in body_names
    assert {"base", "FL_hip", "arm_base", "link1", "link6"} <= set(body_names)


@pytest.mark.slow
def test_wbc2p_unified_frame_matches_reference_layout():
    """Unified2's 63 entries must retain the original observation semantics."""
    pytest.importorskip("mujoco", reason="mujoco not installed")
    cfg = compose_config("wbc2p", "mujoco", ["stage=stage2"], task="go2")
    cfg.algo.num_envs = 1
    cfg.env.domain_rand.update(_DISABLED_DOMAIN_RAND)
    env = _make_wm_env(cfg, 1)
    try:
        env.reset()
        command = env.command_manager.get_term("task")
        command.enable_velocity_hold()
        command.set_velocity_command(np.array([0.2, -0.1, 0.4]))
        state = env.step(np.zeros((1, 18), dtype=np.float32))
        frame = state.obs["obs"][:, -63:]
        robot = env.robot_state
        np.testing.assert_allclose(frame[:, :18], robot.joint_pos - robot.default_joint_pos)
        np.testing.assert_allclose(frame[:, 18:30], robot.joint_vel[:, :12] * 0.05)
        np.testing.assert_allclose(frame[:, 30:48], 0.0)
        np.testing.assert_allclose(frame[:, 48:51], [[0.4, -0.2, 0.1]], atol=1e-6)
        np.testing.assert_allclose(frame[:, 59:63], np.sin(2 * np.pi * command.feet_phase))
        np.testing.assert_allclose(state.obs["critic"][:, -9:-7], 0.0)
        assert float(state.info["wbc2p_hybrid_beta"]) == pytest.approx(0.5)
        np.testing.assert_allclose(state.reward, state.info["wbc2p_reward"][:, 0])
        assert "wbc2p/reward_raw" in state.info["log"]
        assert 0.0 <= state.info["log"]["wbc2p/leg_target_clip_fraction"] <= 1.0
        command.set_velocity_command(np.zeros(3))
        phase_before = command.feet_phase.copy()
        standing = env.step(np.zeros((1, 18), dtype=np.float32))
        np.testing.assert_allclose(standing.obs["obs"][:, -4:], 1.0)
        assert np.any(command.feet_phase != phase_before)
        np.testing.assert_allclose(
            command.feet_phase[:, [0, 3]],
            (command.feet_phase[:, [1, 2]] + 0.5) % 1.0,
        )
    finally:
        env.close()


def test_wbc2p_contact_reward_uses_stance_phase_when_standing():
    from legged_manipulation_unilab.tasks.go2_arm.manager_env import (
        _wbc2p_desired_contact,
    )

    phases = np.array([[0.25, 0.75, 0.5, 0.0]], dtype=np.float32)
    standing = _wbc2p_desired_contact(phases, np.zeros((1, 3)), 0.07)
    moving = _wbc2p_desired_contact(phases, np.array([[0.4, 0.0, 0.0]]), 0.07)
    assert np.all(standing > 0.99)
    assert moving[0, 0] > 0.99
    assert moving[0, 1] < 0.01
    assert moving[0, 2] == pytest.approx(0.5, abs=0.001)


@pytest.mark.slow
def test_wbc2p_stage1_reward_excludes_frozen_arm_from_leg_penalties():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    cfg = compose_config(
        "wbc2p", "mujoco", ["stage=stage1", "reward.raibert_heuristic.weight=-10.0"], task="go2"
    )
    cfg.algo.num_envs = 1
    cfg.env.domain_rand.update(_DISABLED_DOMAIN_RAND)
    env = _make_wm_env(cfg, 1)
    try:
        env.reset()
        arm_only_action = np.zeros((1, 18), dtype=np.float32)
        arm_only_action[:, 12:] = 0.5
        state = env.step(arm_only_action)
        log = state.info["log"]
        force_view = env.scene.bind_sensor_data(
            ("FL_foot_contact", "FR_foot_contact", "RL_foot_contact", "RR_foot_contact")
        )
        assert force_view.dimensions == (3, 3, 3, 3)
        assert log["reward/action_rate"] == pytest.approx(0.0)
        assert log["reward/dof_pos_limits"] == pytest.approx(0.0)
        assert log["reward/raibert_heuristic"] < 0.0
        assert log["wbc2p/reward_leg"] == pytest.approx(
            log["wbc2p/leg_positive"] * log["wbc2p/leg_penalty_factor"]
        )
    finally:
        env.close()


def test_go2_arm_robot_actuators_have_unique_names():
    robot = ET.parse(
        ASSETS_ROOT_PATH / "robots/go2_arm/go2_with_arm_mjx_full_collision.xml"
    ).getroot()
    names = [element.attrib["name"] for element in robot.findall("./actuator/*")]
    assert len(names) == 18
    assert len(set(names)) == len(names)
    assert all(names)


@pytest.mark.slow
def test_go2_arm_playback_oracle_is_visual_model():
    """Discarded-visual physics models must not be used for video rendering."""
    pytest.importorskip("mujoco", reason="mujoco not installed")
    from unisim.backend.mujoco.playback import resolve_render_play_model_files

    env = _make_env(num_envs=1)
    try:
        with tempfile.TemporaryDirectory(prefix="go2-arm-playback-") as tmp_dir:
            model_file = resolve_render_play_model_files(env, num_envs=1, tmp_dir=tmp_dir)
        model_files = [model_file] if isinstance(model_file, str) else list(model_file)
        assert len(model_files) == 1
        assert model_files[0].endswith("scene_flat.xml")
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_mba_reset_step_contract():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2)
    try:
        assert env.obs_groups_spec == {"obs": 380, "critic": 79}
        assert env.action_space.shape == (18,)
        obs, _ = env.reset()
        assert obs["obs"].shape == (2, 380)
        state = env.step(np.zeros((2, 18), dtype=np.float32))
        assert state.reward.shape == (2,)
        assert torch.isfinite(state.reward).all()
        assert state.obs["obs"].shape == (2, 380)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_effort_reward_terms_use_physics_state():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    cfg = compose_config(
        "wbc2p",
        "mujoco",
        [
            "reward.dof_pos_limits.weight=-10.0",
            "reward.torques.weight=-0.0002",
            "reward.loco_energy.weight=-0.0002",
            "reward.dof_acc.weight=-2.5e-07",
        ],
    )
    cfg.algo.num_envs = 2
    env = _make_wm_env(cfg, 2)
    try:
        env.reset()
        state = env.step(np.zeros((2, 18), dtype=np.float32))
        reward_log = state.info["log"]

        assert {
            "reward/dof_pos_limits",
            "reward/torques",
            "reward/loco_energy",
            "reward/dof_acc",
        } <= set(reward_log)
        assert torch.isfinite(state.reward).all()
        assert reward_log["reward/torques"] < 0.0
        assert reward_log["reward/loco_energy"] < 0.0
        assert reward_log["reward/dof_acc"] < 0.0
    finally:
        env.close()


_ARM_TOUCH_SENSOR_NAMES = (
    "arm_touch_base",
    "arm_touch_link1",
    "arm_touch_link2",
    "arm_touch_link3",
    "arm_touch_link4",
    "arm_touch_link5",
    "arm_touch_link6",
    "arm_touch_eef",
    "arm_touch_g2base",
)


def _reward_terms(env) -> dict:
    manager = env.reward_manager
    return {
        name: manager._term_cfgs[manager.active_terms.index(name)].func
        for name in manager.active_terms
    }


def _home_keyframe_qpos() -> np.ndarray:
    root = ET.parse(ASSETS_ROOT_PATH / "robots/go2_arm/scene_flat.xml").getroot()
    for key in root.findall("./keyframe/key"):
        if key.attrib.get("name") == "home":
            return np.asarray(
                [float(item) for item in key.attrib["qpos"].split()], dtype=np.float64
            )
    raise AssertionError("scene_flat.xml does not declare a 'home' keyframe")


def test_go2_arm_scene_declares_home_keyframe_default():
    _ensure_registered()
    registry = _registry_module()
    cfg = registry.materialize_env_config("Go2ArmManipLoco")
    assert cfg.scene.default_keyframe_name == "home"


@pytest.mark.slow
def test_go2_arm_default_state_uses_home_keyframe():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2)
    try:
        keyframe = _home_keyframe_qpos()
        robot = env.robot_state
        default_joint_pos = np.asarray(robot.default_joint_pos, dtype=np.float64)
        default_joint_pos = default_joint_pos.reshape(env.num_envs, -1)
        expected_joint_pos = np.broadcast_to(keyframe[-18:], default_joint_pos.shape)
        np.testing.assert_allclose(default_joint_pos, expected_joint_pos, atol=1e-7)
        default_root_state = np.asarray(robot.default_root_state, dtype=np.float64)
        default_root_state = default_root_state.reshape(env.num_envs, -1)
        np.testing.assert_allclose(default_root_state[:, 2], keyframe[2], atol=1e-7)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_gait_reward_terms_read_matching_sensor_channels():
    """Gait rewards must read the same backend channels the formulas name.

    Guards the flat sensor block against width drift: foot-contact sensors are
    1-wide in the MJCF, so any offset that assumes 3-wide feet sensors silently
    repoints swing_feet_z / contact / foot_drag / arm_collision at other data.
    """
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(
        num_envs=2,
        reward_names=("contact", "swing_feet_z", "arm_collision", "foot_drag"),
    )
    try:
        terms = _reward_terms(env)
        command = env.command_manager.get_term("task")
        num_envs = env.num_envs

        def sensor(name: str, column: int) -> np.ndarray:
            data = np.asarray(env._backend.get_sensor_view(name, device=env.device), dtype=np.float64)
            return data.reshape(num_envs, -1)[:, column]

        env.reset()
        for _ in range(15):
            state = env.step(np.zeros((num_envs, 18), dtype=np.float32))
            assert torch.isfinite(state.reward).all()

        forces = np.stack([sensor(name, -1) for name in env._cfg.sensor.feet_force], axis=1)
        heights = np.stack([sensor(name, 2) for name in env._cfg.sensor.feet_pos], axis=1)
        touch_total = np.zeros(num_envs, dtype=np.float64)
        for name in _ARM_TOUCH_SENSOR_NAMES:
            touch_total += sensor(name, 0)

        phase = np.asarray(command.feet_phase, dtype=np.float64)
        target = float(env._cfg.reward_parameters.target_foot_height)
        swing = phase >= 0.6
        stance = phase < 0.6
        expected_swing = (
            np.sum(np.exp(-np.square(heights - target) / 0.01) * swing, axis=1) / heights.shape[1]
        )
        expected_contact = np.sum((forces > 0.1) == stance, axis=1) / forces.shape[1]
        expected_drag = np.sum(
            np.square(np.clip(target / 2.0 - heights, 0.0, None)) * (forces < 0.5), axis=1
        )

        assert np.allclose(terms["swing_feet_z"](env, name="swing_feet_z"), expected_swing)
        assert np.allclose(terms["contact"](env, name="contact"), expected_contact)
        assert np.allclose(terms["foot_drag"](env, name="foot_drag"), expected_drag)
        assert np.allclose(terms["arm_collision"](env, name="arm_collision"), touch_total)
    finally:
        env.close()


_CURRICULUM_ON = {
    "curriculum_config": {
        "enable": True,
        "threshold": 0.8,
        "step_size": [0.1, 0.05, 0.1],
        "max_vel_limit": [1.0, 0.4, 0.8],
    }
}


def _vel_limit(command) -> tuple[np.ndarray, np.ndarray]:
    low, high = command._task_cfg.command_config.vel_limit
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)


@pytest.mark.slow
def test_go2_arm_command_curriculum_expands_vel_limit_at_reset():
    """A well-tracked episode must expand vel_limit and clear its accumulators."""
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2, extra=dict(_CURRICULUM_ON))
    try:
        command = env.command_manager.get_term("task")
        env.reset()
        low_before, high_before = _vel_limit(command)
        command._episode_tracking_sum[:] = 100.0  # 1.0 per step for 100 steps
        command._episode_steps[:] = 100
        command.reset(torch.arange(2))
        low_after, high_after = _vel_limit(command)
        np.testing.assert_allclose(
            high_after, np.clip(high_before + [0.1, 0.05, 0.1], 0.0, [1.0, 0.4, 0.8])
        )
        np.testing.assert_allclose(
            low_after,
            np.clip(low_before - np.array([0.1, 0.05, 0.1]), -np.array([1.0, 0.4, 0.8]), 0.0),
        )
        assert np.all(command._episode_tracking_sum == 0.0)
        assert np.all(command._episode_steps == 0)
        assert command._expansion_count == 1
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_command_state_logged_each_step():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2)
    try:
        env.reset()
        state = env.step(np.zeros((2, 18), dtype=np.float32))
        log = state.info["log"]
        # Registry defaults (no him owner yaml here): [[-0.6,-0.4,-0.8],[1.0,0.4,0.8]].
        assert log["command/vel_high_x"] == pytest.approx(1.0)
        assert log["command/vel_low_z"] == pytest.approx(-0.8)
        assert log["command/curriculum_expansions"] == 0
        command = env.command_manager.get_term("task")
        assert command.gait_frequency == pytest.approx(env._cfg.command_config.gait_frequency)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_command_curriculum_disabled_keeps_vel_limit():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2)
    try:
        command = env.command_manager.get_term("task")
        env.reset()
        low_before, high_before = _vel_limit(command)
        command._episode_tracking_sum[:] = 1.0
        command._episode_steps[:] = 100
        command.reset(torch.arange(2))
        np.testing.assert_allclose(_vel_limit(command)[0], low_before)
        np.testing.assert_allclose(_vel_limit(command)[1], high_before)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_tracking_reward_records_curriculum_progress():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2, extra=dict(_CURRICULUM_ON))
    try:
        command = env.command_manager.get_term("task")
        env.reset()
        assert np.all(command._episode_tracking_sum == 0.0)
        env.step(np.zeros((2, 18), dtype=np.float32))
        assert np.all(command._episode_tracking_sum > 0.0)
        assert np.all(command._episode_steps == 1)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_play_profile_scene_keeps_home_keyframe():
    """The play-profile adapter rebuilds the scene around the materialized
    model as a bare SceneCfg without default_keyframe_name; without the
    factory invariant the eval/play env silently reverts to all-zero qpos0
    defaults and every policy falls at spawn."""
    pytest.importorskip("mujoco", reason="mujoco not installed")
    from unilab.base.scene import SceneCfg

    _ensure_registered()
    registry = _registry_module()
    bare_scene = SceneCfg(model_file=str(ASSETS_ROOT_PATH / "robots/go2_arm/scene_flat.xml"))
    env = registry.make(
        "Go2ArmManipLoco",
        sim_backend="mujoco",
        num_envs=1,
        env_cfg_override={
            "rewards": _reward_override(),
            "reward_parameters": {"tracking_sigma": 0.25, "base_height_target": 0.3},
            "domain_rand": dict(_DISABLED_DOMAIN_RAND),
            "scene": bare_scene,
        },
    )
    try:
        assert env._cfg.scene.default_keyframe_name == "home"
        default_joint_pos = env.robot_state.default_joint_pos[0, :3]
        np.testing.assert_allclose(default_joint_pos, [0.1, 0.8, -1.5], atol=1e-6)
    finally:
        env.close()


@pytest.mark.slow
def test_go2_arm_ee_goal_world_available_for_play_overlay():
    pytest.importorskip("mujoco", reason="mujoco not installed")
    env = _make_env(num_envs=2)
    try:
        env.reset()
        state = env.step(np.zeros((2, 18), dtype=np.float32))
        goal_world = np.asarray(env.command_manager.get_term("task").curr_ee_goal_world)
        assert goal_world.shape == (2, 3)
        assert np.isfinite(goal_world).all()
        assert torch.isfinite(state.obs["obs"]).all()
    finally:
        env.close()

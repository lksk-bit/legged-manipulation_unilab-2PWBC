"""SharedWM runs the real GPU backend with its configured task contract."""

import numpy as np
import pytest
import torch

from legged_manipulation_unilab.algos.sharedwm.bridge import TaskBridge
from legged_manipulation_unilab.algos.sharedwm.learner import Learner
from legged_manipulation_unilab.algos.sharedwm.replay import Replay
from legged_manipulation_unilab.algos.sharedwm.task import Task
from legged_manipulation_unilab.cli import compose_config
from legged_manipulation_unilab.tasks.go2_arm import manager_env
from legged_manipulation_unilab.tasks.l1_w_arm.rewards import L1WArmReward
from legged_manipulation_unilab.training.sharedwm import (
    Collector,
    IterationMetrics,
    _make_env,
    resume,
    save_checkpoint,
)


@pytest.mark.slow
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(("robot", "width"), [("go2", 18), ("l1w", 22)])
def test_mjwarp_control_and_randomization(robot, width, graph):
    if not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("warp")
    cfg = compose_config("sharedwm", "mjwarp", [
        f"training.cuda_graph={str(graph).lower()}",
        "env.domain_rand.enabled=true",
        "env.domain_rand.randomize_action_delay=true",
        "env.domain_rand.action_delay_probability=1.0",
        "env.domain_rand.push_interval=2",
    ], task=robot)
    env = _make_env(cfg, 3, collector_observations=True, device="cuda:0", training_autoreset=True)
    try:
        assert not env.masked_autoreset  # Physical randomization uses row-selected resets.
        env.set_autoreset(False)
        env.reset(seed=31)
        bridge = TaskBridge(env)
        task = Task(bridge, cfg.bptt.termination_softness).to(env.device)
        assert env.backend.backend_type == "mjwarp"
        assert bridge.layout.joint_count == width
        assert bridge.action.action_delayed.all()
        state = bridge.state()
        assert state.device == env.device
        assert state.shape == (3, bridge.layout.state_dim)
        robot_position, _ = bridge.command.ee_yaw_pose()
        predicted_position, _ = task.ee(state)
        torch.testing.assert_close(robot_position, predicted_position, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(
            env.get_physics_state_snapshot()[:, 1:4],
            env.backend.get_state_views("qpos")["qpos"][:, :3].cpu().numpy(),
        )

        gains = env.cfg.position_actuator_gains()
        indices = gains.get("actuator_ids", slice(None))
        for actual, key in zip(env.backend.get_actuator_gains(), ("kp", "kd"), strict=True):
            np.testing.assert_allclose(actual[indices], gains[key], atol=1e-5)

        bridge.command.enable_velocity_hold()
        bridge.command.set_velocity_command(np.array([0.2, 0.0, 0.3], dtype=np.float32))
        context = bridge.context()
        assert context[:, 0].unique().numel() > 1
        action = torch.linspace(-0.5, 0.5, width, device=env.device).repeat(3, 1)
        for _ in range(3):
            command = torch.as_tensor(bridge.current_command(), device=env.device)
            expected, _ = task.control(action, bridge.controller(), command, action[:, :2] * 0)
            step = env.step(action)
            torch.testing.assert_close(bridge.action._target, expected)
            torch.testing.assert_close(
                env.backend.get_state_views("ctrl", device=env.device)["ctrl"], expected
            )
            assert step.reward.isfinite().all()
            assert "reward/orientation_control" in step.info["log"]
        env.reset(torch.tensor([1], device=env.device))
        new_context = bridge.context()
        torch.testing.assert_close(context[[0, 2]], new_context[[0, 2]])
        assert (context[1] != new_context[1]).any()
        assert torch.isfinite(bridge.state()).all()
        if graph:
            assert all(
                env.collection_cuda_graphs[name].replays > 0
                for name in ("action", "command_clocks", "command_publish", "reward")
            )
    finally:
        env.close()


@pytest.mark.slow
def test_cuda_graph_preserves_updates_on_resume(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    pytest.importorskip("mujoco_warp")
    device = "cuda:0"
    checkpoint = None
    for run_number in (1, 2):
        cfg = compose_config("sharedwm", "mjwarp", [
            "training.cuda_graph=true", "world_model.hidden_dims=[32,32]",
            "world_model.prediction_window=3", "world_model.batch_size=8",
            "policy.hidden_dims=[32,32]", "bptt.horizon=4", "bptt.batch_size=8",
            "bptt.critic_epochs=2",
        ], task="l1w")
        env = _make_env(cfg, 6, collector_observations=True, device=device)
        try:
            env.set_autoreset(False)
            env.reset(seed=13)
            bridge = TaskBridge(env)
            learner = Learner(Task(bridge, 0.08).to(device), bridge, cfg, device)
            if checkpoint is not None:
                assert resume(learner, checkpoint, cfg) == 3
            replay = Replay(16, env.num_envs, device, 17)
            collector = Collector(learner, replay, env, bridge, cfg)
            collection = collector.collect(6)
            assert collection["Perf/cuda_graph_collection_policy_replays"] == 5
            assert collection["Perf/cuda_graph_collection_reward_replays"] == 5
            assert all(graph.replays > 0 for graph in env.collection_cuda_graphs.values())
            for _ in range(3):
                for _ in range(cfg.world_model.updates):
                    stats = learner.train_dynamics(replay.sample(3, 8))
                    assert torch.isfinite(stats["WorldModel/loss"])
                batch = replay.sample(1, 8, cfg.policy.history_length)
                # Exercise an exact zero in the survival product.
                batch["elapsed"][0, 0] = round(env.cfg.max_episode_seconds / env.step_dt) - 1
                stats = learner.train_policies(batch)
                for name in learner.names:
                    assert torch.isfinite(stats[f"Loss/{name}_actor"])
                    assert torch.isfinite(stats[f"Loss/{name}_critic"])
            assert learner.device_schedule.graph.replays == 2
            assert learner.wm_update.replays == 11
            assert learner.actor_update.replays == learner.critic_update.replays == 2
            expected = {
                "world_model": 12 * run_number, "leg_actor": 3 * run_number,
                "leg_critic": 24 * run_number,
            }
            expected.update(arm_actor=3 * run_number, arm_critic=24 * run_number)
            for name, opt in learner.optimizers.items():
                assert opt.param_groups[0]["fused"] and opt.param_groups[0]["capturable"]
                assert all(s["step"].item() == expected[name] for s in opt.state.values())
            if run_number == 1:
                save_checkpoint(tmp_path, 2, learner, cfg)
                checkpoint = torch.load(tmp_path / "model_2.pt", map_location=device, weights_only=True)
            else:
                # The captured Adam update must honor the device veto, even
                # when the host inspects the verdict only at the phase boundary.
                parameter = next(learner.world.parameters())
                weight = parameter.detach().clone()
                step = learner.optimizers["world_model"].state[parameter]["step"].clone()
                learner._invalid_gradient.fill_(1)
                learner.train_dynamics(replay.sample(3, 8), diagnostics=False)
                torch.testing.assert_close(parameter, weight, atol=0, rtol=0)
                torch.testing.assert_close(
                    learner.optimizers["world_model"].state[parameter]["step"], step,
                )
                with pytest.raises(FloatingPointError, match="non-finite gradient"):
                    learner.check_gradients()
        finally:
            env.close()


@pytest.mark.slow
@pytest.mark.parametrize(
    ("robot", "host_reward"),
    [("go2", manager_env.Go2ArmReward), ("l1w", L1WArmReward)],
)
def test_device_rewards_match_host_and_replay_clocks(robot, host_reward, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    pytest.importorskip("mujoco_warp")
    cfg = compose_config("sharedwm", "mjwarp", [], task=robot)
    env = _make_env(cfg, 4, collector_observations=True, device="cuda:0")
    try:
        env.set_autoreset(False)
        env.reset(seed=31)
        bridge = TaskBridge(env)
        command = bridge.command
        host = manager_env.Go2ArmManipLocoCommand(command.cfg, env)
        with monkeypatch.context() as patch:
            patch.setattr(env, "device_task", False)
            refs = []
            for key in env.reward_manager.active_terms:
                term = env.reward_manager.get_term_cfg(key)
                term.weight = term.weight or 1.0
                refs.append((term.params["name"], host_reward(term, env)))

        command.set_velocity_command([0.4, 0.2, 0.3])
        # Expire only two rows on the next step to exercise masked EE sampling.
        command.time_left.fill_(0.04)
        command._arm_goal_timer[[0, 2]] = command._traj_total_steps[[0, 2]] - 1
        snapshot = bridge.command_state()
        assert snapshot.is_cuda
        schedule = bridge.command_schedule(snapshot.cpu().numpy(), 4, np.random.default_rng(2))
        assert schedule.shape == (4, env.num_envs, bridge.command_dim)
        np.testing.assert_allclose(schedule[0], bridge.current_command().cpu().numpy(), atol=1e-6)

        compute = env._compute_rewards

        def compare():
            values = env.device_rewards.compute()
            for attr in (*bridge.command_fields[:-1], "plan_raw", "previous_plan_raw"):
                setattr(host, attr, getattr(command, attr).cpu().numpy())
            env._reward_host_sensors = {}
            with monkeypatch.context() as patch:
                patch.setattr(env, "device_task", False)
                patch.setattr(manager_env, "_command", lambda _: host)
                for name, reference in refs:
                    torch.testing.assert_close(
                        values[name], reference(env, name), atol=2e-5, rtol=3e-5,
                        msg=lambda message: f"{name}: {message}",
                    )
            env._reward_host_sensors = None
            # Use the same computed values for the manager, without advancing histories twice.
            with monkeypatch.context() as patch:
                patch.setattr(env.device_rewards, "compute", lambda: values)
                return compute()

        monkeypatch.setattr(env, "_compute_rewards", compare)
        width = bridge.layout.joint_count
        action = torch.linspace(-0.5, 0.5, width, device=env.device).expand(env.num_envs, -1)
        ids = torch.tensor([1], device=env.device)
        for index in range(5):
            plan = torch.tensor([0.25, -0.2], device=env.device).expand(env.num_envs, -1)
            command.set_body_plan(plan, 2 * plan)
            result = env.step(action * (index + 1) / 5)
            assert result.info["log"]["reward/orientation_control"].is_cuda
            if index == 0:
                torch.testing.assert_close(command._arm_goal_timer[[0, 2]], torch.zeros(2, device=env.device, dtype=torch.int32))
                torch.testing.assert_close(command._arm_goal_timer[[1, 3]], torch.ones(2, device=env.device, dtype=torch.int32))
            if index == 2:
                env.reset(ids)
                with monkeypatch.context() as patch:
                    patch.setattr(env, "device_task", False)
                    for _, reference in refs:
                        reference.reset(ids)
    finally:
        env.close()


@pytest.mark.slow
@pytest.mark.parametrize("robot", ["go2", "l1w"])
def test_autoreset_replays_preserve_terminal_transition(robot):
    if not torch.cuda.is_available():
        pytest.skip("MJWarp requires CUDA")
    pytest.importorskip("mujoco_warp")
    cfg = compose_config("sharedwm", "mjwarp", [
        "training.cuda_graph=true", "training.compile=false",
        "world_model.hidden_dims=[32,32]", "policy.hidden_dims=[32,32]",
    ], task=robot)
    env = _make_env(cfg, 4, collector_observations=True, device="cuda:0", training_autoreset=True)
    try:
        env.reset(seed=19)
        bridge = TaskBridge(env)
        learner = Learner(Task(bridge, 0.08).to(env.device), bridge, cfg, env.device)
        replay = Replay(20, 4, env.device, 19)
        collector = Collector(learner, replay, env, bridge, cfg)
        assert env.masked_autoreset
        limit = round(env.cfg.max_episode_seconds / env.step_dt)
        # Warmup, graph capture/replay, and changing masks including an empty mask.
        for t, rows in enumerate(([0], [], [], [1, 2], [], [0, 1, 2, 3])):
            counts = torch.zeros_like(env.episode_length_buf)
            counts[rows] = limit
            env.set_episode_length_buf(counts)
            stats = collector.collect(1)
            done = replay.data["done"][t]
            assert done.tolist() == [i in rows for i in range(4)]
            terminal = replay.data["next_state"][t]
            after = bridge.state()
            torch.testing.assert_close(collector.state, after)
            torch.testing.assert_close(terminal[~done], after[~done])
            assert ((terminal[done] - after[done]).abs().sum(-1) > 0).all()
            assert (replay.data["target"][t][done].abs().sum(-1) > 0).all()
            assert not bridge.action._target[done].count_nonzero()
            for history in collector.history:
                assert not history[done].count_nonzero()
                assert (history[~done].abs().sum((-2, -1)) > 0).all()
        assert stats["Perf/cuda_graph_autoreset_replays"] > 0
        assert replay.episode.tolist() == [2, 2, 2, 1]
    finally:
        env.close()


def test_async_metrics_snapshot_survives_graph_output_reuse():
    if not torch.cuda.is_available():
        pytest.skip("CUDA metric readback requires a CUDA device")
    device = torch.device("cuda")
    live = torch.tensor(3., device=device)
    invalid = torch.tensor(0., device=device)
    stats = {
        "loss": live, "_invalid_gradient": invalid, "Perf/collection_time": 1.,
        "Perf/world_model_time": 1., "Perf/bptt_time": 1., "Perf/simulation_time": 0.5,
        "Perf/collection_steps_per_env": 3,
    }
    first = IterationMetrics(0, stats, device)
    live.fill_(9)
    invalid.fill_(1)
    second = IterationMetrics(1, stats, device)
    assert first.finish(4)["loss"] == 3.
    with pytest.raises(FloatingPointError, match="non-finite gradient"):
        second.finish(4)

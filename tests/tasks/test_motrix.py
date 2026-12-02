"""Exercise the installed MotrixSim backends through a real 2PWBC task."""

import pytest
import torch

from legged_manipulation_unilab.algos.wbc2p.bridge import TaskBridge
from legged_manipulation_unilab.algos.wbc2p.task import Task
from legged_manipulation_unilab.cli import compose_config
from legged_manipulation_unilab.training.keyboard_play import _load_viewer_model
from legged_manipulation_unilab.training.wbc2p import _make_env


@pytest.mark.slow
@pytest.mark.parametrize(("robot", "width", "context_width"), [("go2", 18, 89), ("l1w", 22, 103)])
@pytest.mark.parametrize(("sim", "native", "device"), [("motrix", "motrix", "cpu"), ("mtxwarp", "motrix_gpu", "cuda:0")])
def test_motrix_live_state_and_sensors(robot, width, context_width, sim, native, device):
    pytest.importorskip("motrixsim")
    if sim == "mtxwarp":
        from unisim.backend.motrix_gpu.dependencies import motrix_gpu_available

        if not torch.cuda.is_available() or not motrix_gpu_available():
            pytest.skip("MtxWarp requires the pinned GPU runtime and CUDA")

    cfg = compose_config("wbc2p", sim, [
        "stage=stage2", "env.domain_rand.enabled=true", "env.domain_rand.randomize_action_delay=true",
        "env.domain_rand.action_delay_probability=1.0",
    ], task=robot)
    env = _make_env(cfg, 3, collector_observations=True, device=device)
    try:
        env.reset(seed=31)
        bridge = TaskBridge(env)
        task = Task(bridge, True, cfg.bptt.termination_softness).to(device)
        assert env.backend.backend_type == native
        assert bridge.layout.joint_count == width
        assert bridge.action.action_delayed.all()
        ctx = torch.as_tensor(bridge.context(), device=device)
        assert ctx.shape == (3, context_width)
        assert ctx[:, 0].unique().numel() > 1
        root_quat = torch.as_tensor(env.robot_state.root_link_quat_w, device=device)
        snapshot = torch.as_tensor(env.get_physics_state_snapshot(), device=device)
        torch.testing.assert_close((root_quat * snapshot[:, 4:8]).sum(-1).abs(), torch.ones_like(root_quat[:, 0]))
        assert _load_viewer_model(env).nq == width + 7
        pos, quat = task.ee(torch.as_tensor(bridge.state(), device=device))
        real_pos, real_quat = (torch.as_tensor(x, device=device) for x in bridge.command.ee_yaw_pose())
        torch.testing.assert_close(real_pos, pos, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close((real_quat * quat).sum(-1).abs(), torch.ones_like(pos[:, 0]))

        support = torch.zeros((3, 4), device=device)
        effort = torch.zeros((3, width), device=device)
        action = torch.linspace(-0.1, 0.1, width, device=device).expand(3, -1)
        for _ in range(10):
            step = env.step(action)
            state = torch.as_tensor(bridge.state(), device=device)
            assert state.isfinite().all() and step.reward.isfinite().all()
            vertical = state[:, bridge.layout.force][:, 2::3]
            assert (vertical >= -1e-5).all()
            support = torch.maximum(support, vertical)
            effort = torch.maximum(effort, state[:, bridge.layout.torque].abs())
        assert (support.amax(0) > 1).all()
        if robot == "l1w":
            assert (effort[:, bridge.layout.wheels].amax(0) > 0).all()
        assert effort.max() > 1
    finally:
        env.close()

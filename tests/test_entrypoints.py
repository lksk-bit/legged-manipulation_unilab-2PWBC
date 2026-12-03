"""Command-line and Hydra contracts for the two 2PWBC tasks."""

import pytest
from omegaconf import OmegaConf

from legged_manipulation_unilab.cli import _main, compose_config
from legged_manipulation_unilab.interactive import main as interactive_main
from legged_manipulation_unilab.training import wbc2p


@pytest.mark.parametrize(
    ("task", "registered_name"),
    [("go2", "Go2ArmManipLoco"), ("l1w", "L1WArmManipLoco")],
)
@pytest.mark.parametrize("sim", ["mujoco", "mjwarp", "motrix", "mtxwarp"])
def test_wm_task_entrypoint(task, registered_name, sim, capsys, monkeypatch):
    monkeypatch.setattr(wbc2p, "train", lambda cfg: pytest.fail("Unexpected training"))
    _main(play=False, argv=["--task", task, "--sim", sim, "--cfg"])
    cfg = OmegaConf.create(capsys.readouterr().out)
    assert cfg.training.task_name == registered_name
    assert cfg.training.sim_backend == sim
    assert cfg.training.log_root == f"logs/2pwbc-{sim}"
    assert cfg.algo.algo == "wbc2p"
    assert cfg.algo.utd == 0.4
    assert cfg.bptt.batch_size == 512 and cfg.world_model.updates == 4
    assert cfg.env.domain_rand.enabled is False
    assert cfg.env.domain_rand.randomize_action_delay is False
    assert set(cfg.algo) == {
        "algo",
        "algo_log_name",
        "seed",
        "num_envs",
        "num_steps_per_env",
        "utd",
        "max_iterations",
        "save_interval",
        "load_run",
        "checkpoint",
    }


def test_wm_training_rejects_evaluation_options():
    with pytest.raises(SystemExit) as result:
        _main(play=False, argv=["--run", "irrelevant"])
    assert result.value.code == 2


@pytest.mark.parametrize("interface", ["legged-eval", "2pwbc-play"])
@pytest.mark.parametrize("sim", [None, "mjwarp", "motrix", "mtxwarp"])
def test_wm_playback_selects_checkpoint(interface, sim, tmp_path, monkeypatch):
    run = tmp_path / "run with spaces"
    run.mkdir()
    for name in ("model_9.pt", "model_10.pt"):
        (run / name).touch()
    calls = []
    monkeypatch.setattr(wbc2p, "play", lambda *args, **kwargs: calls.append((args, kwargs)))
    flags = [] if sim is None else ["--sim", sim]
    if interface == "legged-eval":
        _main(
            play=True, argv=["--run", str(run), "training.device=cpu", "interactive.keyboard=true", *flags]
        )
    else:
        interactive_main(["--run", str(run), "--device", "cpu", *flags])
    options = {"keyboard": True, "sim": sim}
    if interface == "2pwbc-play":
        options.update(record=None, duration=10.0)
    assert calls == [((run / "model_10.pt", "cpu", 1.0), options)]


def test_play_records_selected_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model_99.pt"
    checkpoint.touch()
    video = tmp_path / "rollout.mp4"
    calls = []
    monkeypatch.setattr(wbc2p, "play", lambda *args, **kwargs: calls.append((args, kwargs)))
    interactive_main(["--run", str(checkpoint), "--record", str(video), "--duration", "2.5"])
    [(args, options)] = calls
    assert args[0] == checkpoint
    assert (options["record"], options["duration"]) == (video, 2.5)


def test_wm_identity_and_backend_are_fixed():
    with pytest.raises(ValueError, match="identity"):
        compose_config("wbc2p", "mujoco", ["training={task_name:Unknown}"])
    with pytest.raises(ValueError, match="Unsupported algorithm or simulator"):
        compose_config("wbc2p", "bullet", [])


def test_motrixsim_alias():
    cfg = compose_config("wbc2p", "motrixsim", [])
    assert cfg.training.sim_backend == "motrix"


@pytest.mark.parametrize("task", ["go2", "l1w"])
def test_joint_training_starts_without_checkpoint(task, tmp_path, monkeypatch):
    cfg = compose_config("wbc2p", "mujoco", [
        "training.device=cpu", f"training.log_root={tmp_path}",
    ], task=task)
    calls = []
    monkeypatch.setattr(wbc2p, "_train_run", lambda *args: calls.append(args))
    wbc2p.train(cfg)
    [(config, run, source, _, _)] = calls
    assert source is None and run.is_dir()
    assert run.parent == tmp_path / config.training.task_name


@pytest.mark.parametrize(("device", "enabled"), [("cuda:0", True), ("cpu", False)])
def test_training_optimizations_follow_learner_device(device, enabled):
    cfg = compose_config("wbc2p", "mujoco", [f"training.device={device}"])
    assert str(wbc2p.resolve_training_device(cfg)) == device
    assert cfg.training.compile is enabled and cfg.training.cuda_graph is enabled
    cfg.training.compile = not enabled
    cfg.training.cuda_graph = False
    wbc2p.resolve_training_device(cfg)
    assert cfg.training.compile is not enabled and cfg.training.cuda_graph is False

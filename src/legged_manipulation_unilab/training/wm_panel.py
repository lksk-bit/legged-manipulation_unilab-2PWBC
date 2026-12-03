"""Live SharedWM metrics in the style of Uni-SuperMimic's terminal panel."""

from __future__ import annotations

from collections import deque
from time import monotonic

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text


class TrainingPanel:
    def __init__(self, device, num_envs, iterations, enabled=True, *, sim="mujoco"):
        self.console = Console()
        self.device = device
        self.sim = {"mujoco": "MuJoCo", "mjwarp": "MJWarp", "motrix": "MotrixSim", "mtxwarp": "MtxWarp"}[sim]
        self.num_envs = num_envs
        self.progress = Progress(
            TextColumn("{task.description} {task.completed}/{task.total}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=self.console,
            expand=True,
        )
        self.task = self.progress.add_task("Training", total=iterations, start=False)
        self.history = deque(maxlen=120)
        self.stats = {}
        self.status = "Filling replay"
        self.checkpoint = None
        self.next_refresh = 0.0
        self.pending_iteration = None
        self.live = (
            Live(get_renderable=self.render, console=self.console, auto_refresh=False)
            if enabled and self.console.is_terminal
            else None
        )

    def __enter__(self):
        if self.live is not None:
            self.live.start(refresh=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.live is not None:
            self.live.stop()
        elif self.pending_iteration is not None:
            self._print_summary(self.pending_iteration)

    def start_updates(self, *, compiling=False):
        self.status = "Compiling first update" if compiling else "World model + BPTT"
        self.progress.start_task(self.task)
        if self.live is not None:
            self.live.refresh()
        elif compiling:
            print("Compiling first WM and BPTT update", flush=True)

    def update(self, iteration, stats, checkpoint=None):
        self.status = "World model + BPTT"
        self.stats = stats
        self.history.append(stats["Real/reward_leg"])
        self.progress.advance(self.task)
        if checkpoint is not None:
            self.checkpoint = checkpoint
        self.pending_iteration = iteration
        now = monotonic()
        if now < self.next_refresh:
            return
        self.next_refresh = now + 1.0
        if self.live is not None:
            self.live.refresh()
        else:
            self._print_summary(iteration)
        self.pending_iteration = None

    def _print_summary(self, iteration):
        stats = self.stats
        print(
            f"Training iteration {iteration}: WM={stats['WorldModel/loss']:.5f} "
            f"leg={stats['Loss/leg_actor']:.5f} arm={stats['Loss/arm_actor']:.5f} "
            f"{stats['Perf/total_fps']:,.0f} steps/s",
            flush=True,
        )

    def sparkline(self):
        values = list(self.history)[-25:]
        if not values:
            return ""
        ticks = "▁▂▃▄▅▆▇█"
        try:
            ticks.encode(self.console.encoding or "utf-8")
        except UnicodeEncodeError:
            ticks = " .:-=+*#"
        lo, hi = min(values), max(values)
        return "".join(
            ticks[int((len(ticks) - 1) * (v - lo) / max(hi - lo, 1e-12))] for v in values
        )

    def render(self):
        groups = (
            (
                "World Model",
                (
                    ("State loss", "WorldModel/loss"),
                    ("Final EE error (m)", "WorldModel/final_ee_error_m"),
                ),
            ),
            (
                "Policy",
                (
                    ("Leg actor / critic", "Loss/leg_actor", "Loss/leg_critic"),
                    ("Arm actor / critic", "Loss/arm_actor", "Loss/arm_critic"),
                    ("Leg / arm grad norm", "Policy/leg_grad_norm", "Policy/arm_grad_norm"),
                    ("Imagined leg / arm reward", "Imagined/reward_leg", "Imagined/reward_arm"),
                    ("Final survival", "Imagined/survival"),
                ),
            ),
            (
                self.sim,
                (
                    ("Leg / arm reward", "Real/reward_leg", "Real/reward_arm"),
                    ("Pitch / roll error (°)", "Real/pitch_mae_deg", "Real/roll_mae_deg"),
                    ("Mean episode length", "Real/mean_episode_length"),
                    ("Fall / timeout count", "Real/falls", "Real/timeouts"),
                ),
            ),
            (
                "Timing",
                (
                    ("Steps per second", "Perf/total_fps"),
                    ("Collected steps per env", "Perf/collection_steps_per_env"),
                    ("Collect / learn (s)", "Perf/collection_time", "Perf/learning_time"),
                    ("Simulation step/reset (s)", "Perf/simulation_time"),
                    (
                        "Physics / state update (s)",
                        "Perf/env_physics_time",
                        "Perf/env_update_state_time",
                    ),
                    (
                        "Action / explicit reset (s)",
                        "Perf/env_apply_action_time",
                        "Perf/env_reset_time",
                    ),
                    ("WM / BPTT (s)", "Perf/world_model_time", "Perf/bptt_time"),
                    (
                        "Rollout / actor / critic (s)",
                        "Perf/bptt_rollout_time",
                        "Perf/bptt_actor_time",
                        "Perf/bptt_critic_time",
                    ),
                    (
                        "Leg / arm backward (s)",
                        "Perf/bptt_leg_backward_time",
                        "Perf/bptt_arm_backward_time",
                    ),
                ),
            ),
        )
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(style="cyan")
        table.add_column()
        table.add_column(justify="right")
        for group, rows in groups:
            for i, (label, *keys) in enumerate(rows):
                values = " / ".join(
                    f"{self.stats[key]:.4g}" if key in self.stats else "—" for key in keys
                )
                table.add_row(group if i == 0 else "", label, values)
        trend = self.sparkline()
        footer = Text(f"Leg reward  {trend}") if trend else Text("")
        if self.checkpoint is not None:
            footer.append(f"    Checkpoint  {self.checkpoint.name}", style="dim")
        return Panel(
            Group(
                self.progress,
                Text(f"{self.device}  ·  {self.num_envs} envs  ·  {self.status}"),
                table,
                footer,
            ),
            title="SharedWM",
            border_style="bright_blue",
        )

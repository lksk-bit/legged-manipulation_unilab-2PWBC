"""Open a SharedWM checkpoint with the MuJoCo keyboard viewer."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from legged_manipulation_unilab.sim_backends import SIM_BACKENDS, canonical_backend


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SharedWM keyboard playback")
    parser.add_argument("--run", required=True, help="Checkpoint file, run directory, or log group")
    parser.add_argument("--checkpoint", default="-1", help="Checkpoint iteration or filename")
    parser.add_argument("--device", help="Policy device, for example cpu or cuda:0")
    parser.add_argument("--sim", type=canonical_backend, choices=SIM_BACKENDS, help="Override the checkpoint physics backend")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-keyboard", action="store_true", help="Use sampled task commands")
    parser.add_argument("--record", type=Path, metavar="FILE.mp4", help="Record sampled commands offscreen")
    parser.add_argument("--duration", type=float, default=10.0, help="Seconds of simulation to record (default 10)")
    args = parser.parse_args(argv)
    if args.record is not None:
        if args.record.suffix.lower() != ".mp4":
            parser.error("--record requires an .mp4 output path")
        if not math.isfinite(args.duration) or args.duration <= 0:
            parser.error("--duration must be positive and finite")

    from legged_manipulation_unilab.training import sharedwm

    sharedwm.play(
        sharedwm.checkpoint_path(args.run, args.checkpoint),
        args.device,
        args.speed,
        keyboard=not args.no_keyboard,
        sim=args.sim,
        record=args.record,
        duration=args.duration,
    )


if __name__ == "__main__":
    main()

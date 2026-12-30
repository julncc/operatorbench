"""Command-line interface for evaluation workflows."""

import argparse
from pathlib import Path

from .inference import independent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "problem", type=Path, help="prepared problem folder containing runs and data"
    )
    parser.add_argument("fold", type=int, help="training fold of the saved models")
    parser.add_argument(
        "--grid-size", type=int, required=True, help="evaluation grid side length"
    )
    parser.add_argument(
        "--solver-grid-size", type=int,
        help="override the Datum solver grid while observing on --grid-size",
    )
    physics = parser.add_mutually_exclusive_group()
    physics.add_argument(
        "--diffusivity", type=float,
        help="evaluate isotropic controlled diffusion at one physical diffusivity (κ)",
    )
    physics.add_argument(
        "--wave-speed", type=float,
        help="evaluate isotropic controlled waves at one physical propagation speed",
    )
    physics.add_argument(
        "--principal-angle-degrees", type=float,
        help="set the principal tensor axis for anisotropic diffusion or waves",
    )
    physics.add_argument(
        "--speed-multiplier", type=float,
        help="scale both components of the training recipe's Fourier advection velocity",
    )
    parser.add_argument(
        "--steps", type=int, required=True, help="number of forecast steps"
    )
    parser.add_argument(
        "--seed", type=int, required=True, help="new independent data-generation seed"
    )
    parser.add_argument(
        "--count", type=int, default=16, help="number of independent test trajectories"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new evaluation folder"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Datum generation workers"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--plot-count", type=int, default=5, help="number of trajectories to plot"
    )
    parser.add_argument(
        "--gif-stride",
        type=int,
        default=5,
        help="forecast steps between GIF frames (default: 5; final frame included)",
    )
    parser.add_argument(
        "--max-step", type=float, help="override the solver's maximum internal step"
    )
    parser.add_argument(
        "--max-steps", type=int, help="override the solver's maximum step count"
    )
    parser.add_argument(
        "--solver-dt", type=float, help="override the solver's internal time step"
    )
    args = parser.parse_args()
    independent.evaluate(
        args.problem,
        args.fold,
        grid_size=args.grid_size,
        solver_grid_size=args.solver_grid_size,
        diffusivity=args.diffusivity,
        wave_speed=args.wave_speed,
        principal_angle_degrees=args.principal_angle_degrees,
        speed_multiplier=args.speed_multiplier,
        steps=args.steps,
        seed=args.seed,
        count=args.count,
        output=args.output,
        workers=args.workers,
        device=args.device,
        plot_count=args.plot_count,
        gif_stride=args.gif_stride,
        max_step=args.max_step,
        max_steps=args.max_steps,
        solver_dt=args.solver_dt,
    )


if __name__ == "__main__":
    main()

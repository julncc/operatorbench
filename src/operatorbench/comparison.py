"""Command-line interface for comparison workflows."""

import argparse
from pathlib import Path

from .inference import saved_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path, help="prepared problem directory")
    parser.add_argument("fold", type=int, help="zero-based fold")
    parser.add_argument("--output", type=Path, help="output PNG path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--steps", type=int, help="number of forecast steps (default: all)"
    )
    parser.add_argument(
        "--count", type=int, help="number of test trajectories (default: all)"
    )
    args = parser.parse_args()
    saved_comparison.compare(
        args.problem,
        args.fold,
        output=args.output,
        device=args.device,
        steps=args.steps,
        count=args.count,
    )


if __name__ == "__main__":
    main()

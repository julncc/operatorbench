"""Command-line entry point for experiments, workers and saved-run inspection."""

import argparse
from pathlib import Path
from operatorbench.experiments import workers
from operatorbench.experiments import inspection
from operatorbench.experiments import comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", help="unified experiment JSON")
    parser.add_argument("case_index", nargs="?", type=int, help="zero-based case index")
    parser.add_argument("--resume", action="store_true", help="resume an existing run")
    parser.add_argument(
        "--only-fold", type=int, help="execute one configured fold of the selected case"
    )
    parser.add_argument(
        "--plot-run", type=Path, help="regenerate plots for one saved model run"
    )
    parser.add_argument(
        "--plot-comparison", type=Path, help="compare saved model runs for one problem"
    )
    parser.add_argument("--trajectories-per-role", type=int, default=5)
    parser.add_argument("--plot-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--datum-revision", help="record the Datum source revision")
    parser.add_argument(
        "--operatorbench-revision", help="record the operatorbench source revision"
    )
    parser.add_argument(
        "--worker", choices=("pretrain", "fit", "test"), help=argparse.SUPPRESS
    )
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.only_fold is not None and (
        args.case_index is None or args.plot_run or args.plot_comparison or args.worker
    ):
        parser.error("--only-fold requires a case index and training mode")
    if args.plot_run or args.plot_comparison:
        if (
            (args.plot_run and args.plot_comparison)
            or args.worker
            or args.config
            or args.case_index is not None
            or args.resume
        ):
            parser.error("plot commands cannot be combined with training arguments")
        if args.plot_run:
            print(
                inspection.plot_saved_run(
                    args.plot_run,
                    trajectories_per_role=args.trajectories_per_role,
                    device=args.plot_device,
                )
            )
        else:
            for output in inspection.plot_saved_comparisons(
                args.plot_comparison, device=args.plot_device
            ):
                print(output)
    elif args.worker:
        if args.run_dir is None:
            parser.error("worker requires --run-dir")
        workers._worker(
            args.worker, args.run_dir, resume=args.resume, output=args.output
        )
    else:
        if args.config is None:
            parser.error("config is required")
        revisions = None
        if args.datum_revision is not None or args.operatorbench_revision is not None:
            revisions = {
                "datum": args.datum_revision,
                "operatorbench": args.operatorbench_revision,
            }
        if args.case_index is None:
            outputs = comparisons.run_all_comparisons(
                args.config, resume=args.resume, source_revisions=revisions
            )
            for output in outputs:
                print(output)
        else:
            print(
                comparisons.run_comparison(
                    args.config,
                    args.case_index,
                    resume=args.resume,
                    source_revisions=revisions,
                    **({"only_fold": args.only_fold} if args.only_fold is not None else {}),
                )
            )


if __name__ == "__main__":
    main()

"""Train and evaluate one generated Datum toy case from an OperatorBench config."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from operatorbench.inference.fold_statistics import FOLDS, write_fold_statistics
from operatorbench.inference.parameter_overrides import fixed_parameters
from operatorbench.inference.parameter_sweep import SWEEP_PARAMETERS, sweep_points, write_sweep_summary
from operatorbench.utils import file_sha256, read_json


def _run(module, *args):
    # Each process releases its GPU allocations before the next stage starts.
    command = [sys.executable, "-u", "-m", f"operatorbench.{module}", *map(str, args)]
    subprocess.run(command, check=True)


def _smoke_settings(campaign, case, variants, devices):
    source = case["source"]
    params = source["parameters"]
    params.update(N=16, T=4)
    if "ic_max_mode" in params:
        params["ic_max_mode"] = 4
    if "solver_N" in params:
        params["solver_N"] = 32
    if source["problem"] == "vortex_patches":
        params["solver_N"] = 96
    elif source["problem"] == "shear_advection":
        params["solver_N"] = 64
    if params.get("sampler") == "energy_spectrum":
        params["peak_mode"] = 2.0
    source["n_records"] = len(FOLDS) * variants
    case["task"].update(history=2, frames=4)
    campaign["data"]["workers"] = 1
    campaign["execution"].update(devices=devices, strategy="ddp" if devices > 1 else "auto", workers=0)
    campaign["training"]["batch_size"] = 8
    campaign["visualization"]["trajectories_per_role"] = 1
    sizes = {
        "fno": dict(hidden_channels=4, n_modes=[4, 4], n_layers=1),
        "sno": dict(hidden_channels=4, shears=[], n_layers=1),
        "lsno": dict(shears=[], core_width=2, core_layers=1, warp_flows=1,
                     warp_width=2, warp_modes=2, warp_layers=1, warp_sigma=0.5, warp_steps=1),
    }
    for model, settings in campaign["models"].items():
        settings.update(sizes[model])


def _prepare(template, case_index, smoke, smoke_devices=None):
    if smoke_devices is not None and (
        not smoke or type(smoke_devices) is not int or smoke_devices < 1
    ):
        raise ValueError("--smoke-devices requires --smoke and a positive device count")
    template = Path(template).resolve()
    campaign = read_json(template)
    cases = campaign["data"]["cases"]
    if not 0 <= case_index < len(cases):
        raise ValueError(f"Expected a case index from 0 to {len(cases) - 1}, got {case_index}")
    case = cases[case_index]
    source = case["source"]
    if (source["kind"], source["provider"]) != ("generated", "datum"):
        raise ValueError(f"Case {case['name']} requires an external data source")
    params = source["parameters"]
    keys = params.keys() & SWEEP_PARAMETERS.keys()
    if len(keys) > 1:
        raise ValueError(f"Expected a single sweep parameter for {case['name']}, got {sorted(keys)}")
    sweep_key = next(iter(keys), None)
    folder = "cv5-smoke-1e" if smoke else "cv5-1000e"
    if smoke:
        devices = smoke_devices or 1
        _smoke_settings(campaign, case, len(params[sweep_key]) if sweep_key else 1, devices)
        if devices > 1:
            folder += f"-{devices}devices"
    problem = template.parents[1] / "runs" / "datum-toys" / Path(case["artifact_path"]).name / folder
    # Keep the full saved plan even when training only fold 0, for later resume.
    case.update(folds=list(FOLDS), artifact_path=str(problem))
    campaign["data"]["cases"] = [case]
    campaign["training"]["epochs"] = 1 if smoke else 1000
    campaign["run"].update(case=case["name"], fold=0)
    return campaign, case, problem, sweep_key


def _require(directory, *patterns):
    for pattern in patterns:
        if not any(p.is_file() and p.stat().st_size for p in directory.glob(pattern)):
            raise FileNotFoundError(f"Missing or empty report output: {directory / pattern}")


def _check_training(directory, models, plot_count):
    checkpoints = read_json(directory / "comparison.json")["checkpoints"]
    if checkpoints.keys() != models.keys():
        raise ValueError(f"Incomplete model comparison in {directory}")
    runs = {name: Path(path).parents[1] for name, path in checkpoints.items()}
    channels = len(read_json(next(iter(runs.values())) / "data.json")["layout"]["channels"])
    for channel in range(channels):
        _require(directory, f"channel-{channel:03d}.png")
    for run in runs.values():
        if not read_json(run / "result.json")["test"]:
            raise ValueError(f"Missing held-out test metrics in {run}")
        _require(run, "metrics/version_*/metrics.csv", "plots/loss.png")
        for role in ("train", "val"):
            for index in range(plot_count):
                for channel in range(channels):
                    stem = f"plots/predictions/{role}/trajectory-{index:03d}-channel-{channel:03d}"
                    _require(run, stem + ".png", stem + ".gif")
    return channels, {name.upper(): file_sha256(path) for name, path in checkpoints.items()}


def _check_evaluation(report, expected, count, plot_count, channels, hashes):
    meta = read_json(report / "evaluation.json")
    if any(meta[key] != value for key, value in expected.items()) or len(meta["records"]) != count:
        raise ValueError(f"Independent evaluation settings or population differ in {report}")
    models = meta["models"]
    if {name: info["checkpoint_sha256"] for name, info in models.items()} != hashes:
        raise ValueError(f"Independent evaluation used different checkpoints in {report}")
    _require(report, "metrics.json", "per_step.csv", "per_trajectory.csv", "plots/metrics.png")
    gif_groups = ["comparison", *(Path(info["predictions"]).name for info in models.values())]
    for index in range(min(count, plot_count)):
        for channel in range(channels):
            stem = f"trajectory-{index:04d}-channel-{channel:03d}"
            _require(report, f"plots/{stem}.png")
            for group in gif_groups:
                _require(report, f"plots/gifs/{group}/{stem}.gif")


def _report_fold(problem, fold, campaign, case, sweep_key, count):
    source = case["source"]
    device = "cpu" if campaign["execution"]["accelerator"] == "cpu" else "cuda"
    plot_count = campaign["visualization"]["trajectories_per_role"]
    comparison = problem / "comparisons" / campaign["run"]["name"] / f"fold-{fold}"
    channels, hashes = _check_training(comparison, campaign["models"], plot_count)
    _run("comparison", problem, fold, "--device", device)
    _require(problem, f"comparisons/fold-{fold}-metrics.png")

    seed = source["generation_seed"] + 1
    frames = case["task"]["frames"]
    steps = frames - case["task"]["history"]
    grid = source["parameters"]["N"]
    test_source = {**source, "generation_seed": seed, "n_records": count,
                   "parameters": {**source["parameters"], "T": frames}}
    independent = problem / "independent" / f"fold-{fold}"

    def evaluate(destination, expected_source, plots, *overrides):
        expected = dict(problem=case["name"], fold=fold, grid_size=grid, forecast_steps=steps,
                        gif_stride=1, source=expected_source, training_source=source)
        if destination.exists():
            _check_evaluation(destination, expected, count, plots, channels, hashes)
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep unfinished evaluations outside independent/, even after a hard kill.
        # Both locations are on the case filesystem for atomic publication.
        with TemporaryDirectory(prefix=".evaluation-", dir=problem) as scratch:
            report = Path(scratch) / "report"
            _run("evaluation", problem, fold, "--grid-size", grid, "--steps", steps,
                 "--seed", seed, "--count", count, "--plot-count", plots, "--gif-stride", 1,
                 "--workers", min(count, campaign["data"]["workers"]), "--device", device,
                 "--output", report, *overrides)
            _check_evaluation(report, expected, count, plots, channels, hashes)
            report.rename(destination)

    if sweep_key is None:
        evaluate(independent, test_source, plot_count)
        return
    parameter, _ = SWEEP_PARAMETERS[sweep_key]
    points = sweep_points(source["parameters"][sweep_key], parameter)
    prefix = "kappa" if parameter == "diffusivity" else parameter
    reports = {}
    for value in points:
        reports[value] = independent / f"{prefix}-{value}"
        params = fixed_parameters(test_source, **{parameter: value})
        evaluate(reports[value], {**test_source, "parameters": params}, min(1, plot_count),
                 "--" + parameter.replace("_", "-"), value)
    write_sweep_summary(independent, points, reports, parameter=parameter)


def run_case(template, case_index, *, smoke=False, smoke_devices=None, fold0_only=False, resume=False,
             datum_revision=None, operatorbench_revision=None):
    campaign, case, problem, sweep_key = _prepare(template, case_index, smoke, smoke_devices)
    comparison = problem / "comparisons" / campaign["run"]["name"]
    folds = (0,) if fold0_only else FOLDS
    with TemporaryDirectory(prefix="datum-toy-config-") as scratch:
        config = Path(scratch) / "case.json"
        config.write_text(json.dumps(campaign))
        for fold in folds:
            args = []
            if (resume or fold > 0) and comparison.exists():
                args.append("--resume")
            if fold == 0:
                for flag, revision in (("--datum-revision", datum_revision),
                                       ("--operatorbench-revision", operatorbench_revision)):
                    if revision is not None:
                        args.extend((flag, revision))
            print(f"{case['name']}: fold {fold}, {campaign['training']['epochs']} epoch(s)", flush=True)
            _run("runner", config, 0, "--only-fold", fold, *args)
            _report_fold(problem, fold, campaign, case, sweep_key, 2 if smoke else 16)
            print(f"Verified {case['name']} fold {fold} in {problem}", flush=True)
    if not fold0_only:
        write_fold_statistics({fold: problem for fold in folds}, problem / "cross_validation",
                              run_name=campaign["run"]["name"])
        print(f"Five-fold summaries saved in {problem / 'cross_validation'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to examples/all_experiments.json")
    parser.add_argument("case_index", type=int, help="zero-based case index in the configuration")
    parser.add_argument("--smoke", action="store_true", help="run a small one-epoch experiment")
    parser.add_argument("--smoke-devices", type=int, metavar="N",
                        help="use N devices for the one-epoch check (default: one)")
    parser.add_argument("--fold0-only", action="store_true", help="finish after reporting fold zero")
    parser.add_argument("--resume", action="store_true", help="reuse or continue an existing campaign")
    parser.add_argument("--datum-revision", help="record the Datum revision in a new plan")
    parser.add_argument("--operatorbench-revision", help="record the OperatorBench revision in a new plan")
    args = parser.parse_args()
    run_case(args.config, args.case_index, smoke=args.smoke, smoke_devices=args.smoke_devices,
             fold0_only=args.fold0_only,
             resume=args.resume, datum_revision=args.datum_revision,
             operatorbench_revision=args.operatorbench_revision)


if __name__ == "__main__":
    main()

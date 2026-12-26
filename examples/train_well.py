"""Train FNO, SNO and LSNO, evaluate every test trajectory, and save comparisons.

Run from an environment containing datum[hdf5] and operatorbench[training,visualization].
data-root contains each dataset directory, each with data/train, data/valid and
data/test. Full frame counts come from local HDF5 headers, never from a fixed
sample limit. Configuration, weights, scales and reports are saved per dataset
and seed. Final reports average seeds and preserve test-trajectory variation.

One invocation runs the complete pipeline:
  1. Train each dataset/seed/model using the official training and validation roles.
  2. Restore validation-best weights and compute full-test errors and selected physics.
  3. Save individual and model-comparison plots, tables, loss curves and example GIFs.
  4. Aggregate the requested seeds and save comparison curves and physical metric plots.

Run both datasets with default physical metrics:
  python operatorbench/examples/train_well.py --data-root /data/the_well --output-root /runs/well

Use --physics-config to select physical metrics, --seeds to select repetitions,
and --resume to continue saved training and regenerate reports from completed
models. --plot-count limits field examples only; all test trajectories are scored.
--write-configs-only prepares configurations without training or evaluation.
--pretrain-epochs enables that many one-step LSNO transport epochs before joint
training; FNO and SNO always train directly. Omission keeps pretraining disabled.
"""

import argparse
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.comparisons import run_comparison
from operatorbench.experiments.experiment_config import (
    _comparison_experiment,
    load_comparison,
    load_experiment,
    selected_case,
)
from operatorbench.experiments.run_models import _checkpoint
from operatorbench.experiments.runtime import _comparison_directory
from operatorbench.inference.evaluation_metrics import summarize_forecasts
from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.inference.physical_metrics import (
    default_physics_profiles,
    evaluate_physics,
    normalize_physics_selection,
    physics_profiles,
)
from operatorbench.inference.physical_reports import (
    check_physics_alignment,
    physical_comparison_plots,
    summarize_physics,
    validate_physics,
    write_physics_arrays,
)
from operatorbench.inference.saved_models import check_comparison_data
from operatorbench.inference.seed_reports import aggregate_seed_reports
from operatorbench.models.model_config import build_model
from operatorbench.training.metrics import (
    l1_error,
    l2_error,
    relative_l2_full,
    relative_l2_per_step,
)
from operatorbench.utils import (
    atomic_output,
    checked_output_path,
    check_output_tree,
    read_json,
)
from operatorbench.visualization.evaluation_plots import save_evaluation_gif
from operatorbench.visualization.experiment_plots import (
    JOINT_LOSS_METRICS,
    PRETRAINING_METRICS,
    save_figure,
)
from operatorbench.visualization.metric_plots import metric_comparison_figure
from operatorbench.visualization.rollout_plots import plot_rollout_comparison
from operatorbench.visualization.run_plots import loss_series

DATASETS = {
    "turbulent_radiative_layer_2D": {
        "fields": ["density", "pressure", "velocity"],
        "static_fields": [],
    },
    "helmholtz_staircase": {
        "fields": ["pressure_re", "pressure_im"],
        "static_fields": ["mask"],
    },
}


def native_frames(data_path):
    """Require one common full trajectory length across all local official shards."""
    lengths = {}
    for split in ("train", "valid", "test"):
        directory = Path(data_path) / "data" / split
        files = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix in (".h5", ".hdf5")
        )
        if not files:
            raise ValueError(f"no native HDF5 shards in {directory}")
        for path in files:
            with h5py.File(path, "r") as file:
                time = file["dimensions/time"]
                if time.ndim not in (1, 2) or time.shape[-1] < 2:
                    raise ValueError(
                        f"invalid native time shape in {path}: {time.shape}"
                    )
                lengths[str(path)] = time.shape[-1]
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"native trajectory frame counts differ; no prefix is silently selected: {lengths}"
        )
    return next(iter(lengths.values()))


def build_configuration(
    dataset,
    data_path,
    artifact_path,
    *,
    history=10,
    rollout_steps=10,
    window_stride=1,
    epochs=100,
    batch_size=1,
    accelerator="gpu",
    devices=1,
    workers=0,
    seed=17,
    pretrain_epochs=None,
):
    """Describe three independent models with identical official roles and forecasts."""
    selection = DATASETS[dataset]
    frames = native_frames(data_path)
    if history + rollout_steps > frames:
        raise ValueError(
            f"{dataset}: history + rollout_steps must fit in {frames} native frames"
        )
    return {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": dataset,
                    "artifact_path": str(Path(artifact_path).resolve()),
                    "source": {
                        "kind": "external",
                        "provider": "the_well",
                        "source_id": dataset,
                        "dataset_id": f"{dataset}-local-collection",
                        "dataset_name": dataset,
                        "data_path": str(Path(data_path).resolve()),
                        "nonfinite_policy": "nan_to_num",
                    },
                    "split": {"policy": "official"},
                    "folds": [0],
                    "task": {
                        "fields": list(selection["fields"]),
                        "static_fields": list(selection["static_fields"]),
                        "history": history,
                        "frames": frames,
                    },
                }
            ],
        },
        "models": {
            "fno": {"hidden_channels": 32, "n_modes": [16, 16], "n_layers": 4},
            "sno": {"hidden_channels": 20, "n_layers": 4},
            "lsno": {"core_width": 10, "core_layers": 4},
        },
        "training": {
            "loss": "mse",
            "normalization": "max_abs",
            "epochs": epochs,
            "batch_size": batch_size,
            "rollout_steps": rollout_steps,
            "window_stride": window_stride,
            "checkpoint_steps": True,
        },
        "pretraining": (
            {"enabled": True, "epochs": pretrain_epochs}
            if pretrain_epochs is not None
            else {"enabled": False}
        ),
        "execution": {
            "accelerator": accelerator,
            "devices": devices,
            "strategy": "auto" if devices == 1 else "ddp",
            "workers": workers,
            "pin_memory": accelerator == "gpu",
            "prefetch_factor": 1,
        },
        "run": {
            "name": f"well-history-{history}-rollout-{rollout_steps}-stride-{window_stride}",
            "seed": seed,
            "case": dataset,
            "fold": 0,
            "test_checkpoint": "best",
        },
        "visualization": {"trajectories_per_role": 1},
    }


def _write_json(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with atomic_output(path) as temporary:
        temporary.write_text(content, encoding="utf-8")


def _write_csv(path, columns, rows):
    with atomic_output(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def _campaign_progress(dataset, seed, message):
    """Identify the dataset and training repetition for a real pipeline stage."""
    print(f"[{dataset} · seed {seed}] {message}", flush=True)


def _table_metrics(label, summary):
    """Export numerical and selected physical errors in one scalar result table."""
    rows = []
    for name in (
        "full_relative_l2",
        "l1",
        "l2",
        "mean_square",
        "reference_mean_square",
        "peak_ratio",
    ):
        unit = "ratio" if name in ("full_relative_l2", "peak_ratio") else "native"
        rows.append(
            {
                "model": label,
                "metric": name,
                "mean": (
                    summary[f"{name}_mean"]
                    if f"{name}_mean" in summary
                    else summary[name]
                ),
                "std": summary[f"{name}_std"],
                "unit": unit,
            }
        )
    for name, index in (("one_step_relative_l2", 0), ("final_step_relative_l2", -1)):
        rows.append(
            {
                "model": label,
                "metric": name,
                "mean": summary["relative_l2_per_step_mean"][index],
                "std": summary["relative_l2_per_step_std"][index],
                "unit": "ratio",
            }
        )
    for name, stats in summary.get("physical_metrics", {}).get("metrics", {}).items():
        for reduction in ("final", "rollout"):
            rows.append(
                {
                    "model": label,
                    "metric": f"physics/{name}/{reduction}_error",
                    "mean": stats[f"{reduction}_error_mean"],
                    "std": stats[f"{reduction}_error_std"],
                    "unit": stats["error_unit"],
                }
            )
    return rows


def _test_plots(trajectory, predictions, output, index, history, gif_stride):
    """Render one already-read trajectory, retaining its physical observation times."""
    output = check_output_tree(output)
    reference = trajectory.targets
    for channel in range(reference.shape[-1]):
        name = f"trajectory-{index:04d}-channel-{channel:03d}"
        fields = {name: values[..., channel] for name, values in predictions.items()}
        figure, _ = plot_rollout_comparison(
            reference[..., channel],
            fields,
            first_frame=history,
            show_error=True,
            title=f"{trajectory.ref.record_id} · channel {channel}",
        )
        save_figure(figure, output / f"{name}.png")
        save_evaluation_gif(
            reference[..., channel],
            fields,
            trajectory.times[history:],
            output / f"{name}.gif",
            history=history,
            stride=gif_stride,
        )


def evaluate_test(
    settings,
    directory,
    *,
    device,
    plot_count=3,
    gif_stride=5,
    save_predictions=False,
    plot_cache=None,
    physical_metrics=None,
):
    """Report every saved official test member; plot_count limits field figures only.

    Full trajectories are processed individually. Only scalar final-frame
    diagnostics and per-step errors are retained across trajectories.
    Optional prediction files contain physical-unit (step,x,y,channel) arrays.
    Explicit reruns replace matching report files without modifying raw data.
    Reports and optional caches must stay below the case's artifact_path.
    Existing linked files or directories are rejected before evaluation writes.
    """
    if plot_count < 0 or gif_stride < 1:
        raise ValueError(
            "plot_count must be nonnegative and gif_stride must be positive"
        )
    directory = Path(directory)
    label = settings["model"]["model"].upper()
    spec = selected_case(settings)
    raw_paths = [
        Path(case["source"]["data_path"])
        for case in settings["data"]["cases"]
        if case["source"]["provider"] == "the_well"
    ]
    directory = check_output_tree(
        directory, root=spec.artifact_path, forbidden=raw_paths
    )
    if plot_cache is not None:
        plot_cache = check_output_tree(
            plot_cache,
            root=spec.artifact_path,
            forbidden=raw_paths,
        )
    snapshot = read_json(directory / "data.json")
    case = load_source_case(spec, 0, expected=snapshot)
    selection = normalize_physics_selection(spec.source.dataset_name, physical_metrics)
    checkpoint = _checkpoint(settings, directory)
    model, scale = restore_prediction_model(
        build_model(settings["model"]),
        checkpoint,
        device,
        normalization=settings["training"]["normalization"],
    )
    output = directory / "evaluation"
    check_output_tree(output, root=spec.artifact_path, forbidden=raw_paths)
    output.mkdir(parents=True, exist_ok=True)
    errors, rows, physical_records = [], [], []
    diagnostics = {
        key: [] for key in ("mean_square", "reference_mean_square", "peak_ratio")
    }
    count = case.role_count("test")
    for index in range(count):
        trajectory = case.test[index]
        static = (
            torch.from_numpy(trajectory.static_values)
            if trajectory.static_channels
            else None
        )
        prediction = predict_trajectory(
            model,
            device,
            torch.from_numpy(trajectory.values),
            case.history,
            normalization_scale=scale,
            static_fields=static,
        )
        if selection["metrics"]:
            physical_records.append(evaluate_physics(trajectory, prediction, selection))
        reference = trajectory.targets
        predicted = torch.from_numpy(prediction).to(torch.float64).unsqueeze(0)
        actual = torch.from_numpy(reference).to(torch.float64).unsqueeze(0)
        per_step = relative_l2_per_step(predicted, actual).numpy()
        errors.append(per_step)
        rows.append(
            {
                "test_index": index,
                "record_id": trajectory.ref.record_id,
                "group_id": trajectory.ref.group_id,
                "relative_l2_full": float(relative_l2_full(predicted, actual)),
                "l1": float(l1_error(predicted, actual)),
                "l2": float(l2_error(predicted, actual)),
            }
        )
        final = summarize_forecasts([per_step], [prediction[-1]], [reference[-1]])
        for key, values in diagnostics.items():
            values.append(final[key])
        if index < plot_count:
            _test_plots(
                trajectory,
                {label: prediction},
                output / "plots",
                index,
                case.history,
                gif_stride,
            )
            if plot_cache is not None:
                plot_cache.mkdir(parents=True, exist_ok=True)
                path = plot_cache / f"trajectory-{index:04d}.npy"
                with atomic_output(path, root=spec.artifact_path) as temporary:
                    np.save(temporary, prediction, allow_pickle=False)
        if save_predictions:
            destination = output / "predictions"
            destination.mkdir(exist_ok=True)
            with atomic_output(
                destination / f"trajectory-{index:04d}.npy", root=output
            ) as temporary:
                np.save(temporary, prediction, allow_pickle=False)
        print(
            f"[{case.name}/{label}] Reported test trajectory {index + 1}/{count}",
            flush=True,
        )

    errors = np.stack(errors)
    stats = {"errors": errors.mean(axis=0), "error_std": errors.std(axis=0)}
    for key, values in diagnostics.items():
        values = np.asarray(values, dtype=np.float64)
        stats[key] = float(values.mean())
        stats[f"{key}_std"] = float(values.std())
    summary = {
        "dataset": case.name,
        "model": label,
        "seed": settings["run"]["seed"],
        "checkpoint": str(checkpoint.relative_to(directory)),
        "trajectories": count,
        "history": case.history,
        "forecast_steps": case.layout.shape[0] - case.history,
        "prediction_axes": ["forecast_step", "x", "y", "channel"],
        "prediction_units": "physical",
        "relative_l2_per_step_mean": stats["errors"].tolist(),
        "relative_l2_per_step_std": stats["error_std"].tolist(),
        **{
            key: value
            for key, value in stats.items()
            if key not in ("errors", "error_std")
        },
    }
    for column, prefix in (
        ("relative_l2_full", "full_relative_l2"),
        ("l1", "l1"),
        ("l2", "l2"),
    ):
        values = np.array([row[column] for row in rows], dtype=np.float64)
        summary[f"{prefix}_mean"] = float(values.mean())
        summary[f"{prefix}_std"] = float(values.std())
    physical, arrays = summarize_physics(selection, physical_records)
    if physical is not None:
        for name in physical["metrics"]:
            checked_output_path(
                output / "physics" / f"{name}.png", root=output, forbidden=raw_paths
            )
        summary["physical_metrics"] = physical
        write_physics_arrays(output, arrays)
    else:
        (output / "physical_metrics.npz").unlink(missing_ok=True)
    physical_comparison_plots({label: physical}, output, count)
    _write_json(output / "metrics.json", summary)
    table_rows = _table_metrics(label, summary)
    _write_csv(output / "metrics.csv", tuple(table_rows[0]), table_rows)
    with atomic_output(
        output / "per_trajectory_step_errors.npy", root=output
    ) as temporary:
        np.save(temporary, errors, allow_pickle=False)
    _write_csv(output / "per_trajectory.csv", tuple(rows[0]), rows)
    _write_csv(
        output / "per_step.csv",
        ("forecast_step", "relative_l2_mean", "relative_l2_std"),
        [
            {
                "forecast_step": index + 1,
                "relative_l2_mean": float(mean),
                "relative_l2_std": float(std),
            }
            for index, (mean, std) in enumerate(
                zip(stats["errors"], stats["error_std"])
            )
        ],
    )
    description = SimpleNamespace(name=case.name, fold=case.fold, times=None)
    figure = metric_comparison_figure(
        description,
        {label: {**stats, **summary}},
        count,
        summary["forecast_steps"],
        vorticity=False,
    )
    save_figure(figure, output / "metrics.png")
    return output


def campaign_runs(plan):
    """Select only this campaign's explicit model runs and best checkpoints."""
    experiment = plan["experiment"]
    root = selected_case(experiment).artifact_path
    runs = []
    for name in plan["comparison"]["models"]:
        directory = root / "runs" / f"{experiment['run']['name']}-{name}-fold-0"
        settings = load_experiment(directory / "config.json")
        if (
            settings["model"]["model"] != name
            or settings["run"]["seed"] != experiment["run"]["seed"]
            or settings["run"]["test_checkpoint"] != "best"
        ):
            raise ValueError(
                f"campaign model/seed/checkpoint selection differs: {directory}"
            )
        runs.append((settings, directory, _checkpoint(settings, directory)))
    return runs


def _comparison_losses(runs, output):
    """Compare joint and optional pretraining curves on their own epoch axes."""
    series_by_model = {
        settings["model"]["model"].upper(): loss_series(directory)
        for settings, directory, _ in runs
    }
    rows = []
    for filename, metrics, epoch_label in (
        ("loss.png", JOINT_LOSS_METRICS, "Epoch"),
        ("pretraining.png", PRETRAINING_METRICS, "Pretraining epoch"),
    ):
        selected = {
            label: series
            for label, series in series_by_model.items()
            if any(series[metric] for metric in metrics)
        }
        if not selected:
            checked_output_path(output / filename, root=output).unlink(missing_ok=True)
            continue
        figure, axes = plt.subplots(1, 3, figsize=(16, 4), layout="constrained")
        for label, series in selected.items():
            for axis, (metric, title) in zip(axes, metrics.items()):
                points = sorted(series[metric].items())
                axis.plot([p[0] for p in points], [p[1] for p in points], label=label)
                axis.set(title=title, xlabel=epoch_label)
                axis.grid(True, alpha=0.3)
                rows.extend(
                    {"model": label, "metric": metric, "epoch": epoch, "value": value}
                    for epoch, value in points
                )
        for axis in axes:
            axis.legend()
        save_figure(figure, output / filename)
    _write_csv(output / "loss_curves.csv", ("model", "metric", "epoch", "value"), rows)


def compare_reports(runs, reports, case, output, *, caches, plot_count, gif_stride):
    """Compare the same test population using completed per-model reports and cached examples."""
    raw_paths = [Path(case.snapshot["source"]["data_path"])]
    output = check_output_tree(
        output, root=case.spec.artifact_path, forbidden=raw_paths
    )
    check_comparison_data(runs, case)
    summaries, results, trajectory_rows, step_rows = {}, {}, [], []
    table_rows = []
    first_physics = None
    physics_selected = None
    expected_ids = [ref.record_id for ref in case.membership.test]
    for settings, directory, _ in runs:
        label = settings["model"]["model"].upper()
        report = reports[label]
        summary = read_json(report / "metrics.json")
        if (
            summary["model"],
            summary["seed"],
            summary["dataset"],
            summary["trajectories"],
            summary["history"],
            summary["forecast_steps"],
        ) != (
            label,
            settings["run"]["seed"],
            case.name,
            len(expected_ids),
            case.history,
            case.layout.shape[0] - case.history,
        ):
            raise ValueError(f"model report uses a different forecast task: {report}")
        with (report / "per_trajectory.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if [row["record_id"] for row in rows] != expected_ids:
            raise ValueError(
                f"model report uses different ordered test records: {report}"
            )
        physical = summary.get("physical_metrics")
        enabled = physical is not None
        if physics_selected is None:
            physics_selected = enabled
        elif physics_selected != enabled:
            raise ValueError(
                "physical metric selection differs between compared models"
            )
        if enabled:
            with np.load(
                report / "physical_metrics.npz", allow_pickle=False
            ) as archive:
                arrays = {name: archive[name] for name in archive.files}
            validate_physics(
                physical,
                arrays,
                count=len(expected_ids),
                steps=case.layout.shape[0] - case.history,
            )
            if first_physics is None:
                first_physics = (physical, arrays)
            else:
                check_physics_alignment(physical, arrays, *first_physics)
        summaries[label] = {**summary, "run_directory": str(directory)}
        table_rows.extend(_table_metrics(label, summary))
        results[label] = {
            **summary,
            "errors": np.asarray(summary["relative_l2_per_step_mean"]),
            "error_std": np.asarray(summary["relative_l2_per_step_std"]),
        }
        trajectory_rows.extend({"model": label, **row} for row in rows)
        with (report / "per_step.csv").open(newline="", encoding="utf-8") as file:
            step_rows.extend({"model": label, **row} for row in csv.DictReader(file))
    output.mkdir(parents=True, exist_ok=True)
    _write_json(
        output / "metrics.json",
        {
            "dataset": case.name,
            "seed": runs[0][0]["run"]["seed"],
            "trajectories": len(expected_ids),
            "history": case.history,
            "forecast_steps": case.layout.shape[0] - case.history,
            "models": summaries,
        },
    )
    _write_csv(
        output / "per_trajectory.csv", tuple(trajectory_rows[0]), trajectory_rows
    )
    _write_csv(output / "per_step.csv", tuple(step_rows[0]), step_rows)
    _write_csv(output / "metrics.csv", tuple(table_rows[0]), table_rows)
    physics = {
        label: result.get("physical_metrics") for label, result in results.items()
    }
    physical_comparison_plots(physics, output, len(expected_ids))
    description = SimpleNamespace(name=case.name, fold=case.fold, times=None)
    figure = metric_comparison_figure(
        description,
        results,
        len(expected_ids),
        case.layout.shape[0] - case.history,
        vorticity=False,
    )
    save_figure(figure, output / "metrics.png")
    _comparison_losses(runs, output)
    for index in range(min(plot_count, len(expected_ids))):
        trajectory = case.test[index]
        predictions = {
            label: np.load(cache / f"trajectory-{index:04d}.npy", allow_pickle=False)
            for label, cache in caches.items()
        }
        _test_plots(
            trajectory, predictions, output / "plots", index, case.history, gif_stride
        )
    return output


def run_dataset(
    config_path,
    *,
    resume=False,
    device="cuda",
    plot_count=3,
    gif_stride=5,
    save_predictions=False,
    physical_metrics=None,
):
    """Train all models, score every official test member and save matched plots.

    Physical metrics use the supplied profile; the CLI supplies its default or
    explicitly selected profile. This function returns the model-comparison
    evaluation directory for the subsequent across-seed aggregation.
    """
    plan = load_comparison(config_path)
    spec = selected_case(plan["experiment"])
    check_output_tree(spec.artifact_path, forbidden=[spec.source.data_path])
    selection = normalize_physics_selection(spec.source.dataset_name, physical_metrics)
    seed = plan["experiment"]["run"]["seed"]
    _campaign_progress(
        spec.name, seed, "Running training campaign for FNO, SNO and LSNO."
    )
    campaign = run_comparison(config_path, 0, resume=resume)
    runs = campaign_runs(plan)
    first_settings, first_directory, _ = runs[0]
    case = load_source_case(
        selected_case(first_settings),
        0,
        expected=read_json(first_directory / "data.json"),
    )
    check_comparison_data(runs, case)
    reports, caches = {}, {}
    with tempfile.TemporaryDirectory(
        prefix=".plot-predictions-", dir=campaign
    ) as temporary:
        for settings, directory, _ in runs:
            label = settings["model"]["model"].upper()
            _campaign_progress(
                case.name,
                seed,
                f"{label}: scoring all {case.role_count('test')} test trajectories and saving metrics and plots.",
            )
            caches[label] = Path(temporary) / label
            reports[label] = evaluate_test(
                settings,
                directory,
                device=device,
                plot_count=plot_count,
                gif_stride=gif_stride,
                save_predictions=save_predictions,
                plot_cache=caches[label],
                physical_metrics=selection,
            )
        _campaign_progress(case.name, seed, "Saving model comparison tables and plots.")
        return compare_reports(
            runs,
            reports,
            case,
            campaign / "evaluation",
            caches=caches,
            plot_count=plot_count,
            gif_stride=gif_stride,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("both", *DATASETS), default="both")
    parser.add_argument("--history", type=int, default=10)
    parser.add_argument("--rollout-steps", type=int, default=10)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        help="LSNO transport epochs before joint training; omitted disables pretraining",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument(
        "--plot-count",
        type=int,
        default=3,
        help="test trajectories to plot; all are evaluated",
    )
    parser.add_argument("--gif-stride", type=int, default=5)
    parser.add_argument("--save-predictions", action="store_true")
    physics_group = parser.add_mutually_exclusive_group()
    physics_group.add_argument(
        "--physics-config",
        type=Path,
        help="per-dataset JSON metric selections and physical options",
    )
    physics_group.add_argument(
        "--no-physics",
        action="store_true",
        help="disable physical diagnostics; retain ordinary forecast errors",
    )
    parser.add_argument("--write-configs-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.plot_count < 0 or args.gif_stride < 1:
        parser.error(
            "--plot-count must be nonnegative and --gif-stride must be positive"
        )
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(
            "--seeds must contain distinct seeds; duplicate seeds are not allowed"
        )
    raw_paths = [(args.data_root / name).resolve() for name in DATASETS]
    output_root = check_output_tree(args.output_root, forbidden=raw_paths)
    config_root = output_root / "configs"
    physics_path = config_root / "physical-metrics.json"
    if args.no_physics:
        profiles = physics_profiles({})
    elif args.physics_config is not None:
        profiles = physics_profiles(read_json(args.physics_config))
    elif physics_path.exists():
        profiles = physics_profiles(read_json(physics_path))
    else:
        profiles = default_physics_profiles()
    names = tuple(DATASETS) if args.dataset == "both" else (args.dataset,)
    configurations = []
    for name in names:
        for seed in args.seeds:
            artifact = output_root / name / f"seed-{seed}"
            config = build_configuration(
                name,
                args.data_root / name,
                artifact,
                seed=seed,
                **{
                    key: getattr(args, key)
                    for key in (
                        "history",
                        "rollout_steps",
                        "window_stride",
                        "epochs",
                        "batch_size",
                        "accelerator",
                        "devices",
                        "workers",
                        "pretrain_epochs",
                    )
                },
            )
            path = config_root / name / f"seed-{seed}.json"
            checked_output_path(path, root=output_root, forbidden=raw_paths)
            checked_output_path(artifact, root=output_root, forbidden=raw_paths)
            _comparison_experiment(config, path, 0)
            if path.exists() and read_json(path) != config:
                raise ValueError(
                    f"saved configuration differs; use a new --output-root: {path}"
                )
            campaign = _comparison_directory(artifact, config["run"]["name"])
            checked_output_path(campaign, root=output_root, forbidden=raw_paths)
            configurations.append((name, seed, path, config, campaign.exists()))
    if (
        args.resume
        and not args.write_configs_only
        and not any(exists for _, _, _, _, exists in configurations)
    ):
        raise FileNotFoundError(
            "no existing Well campaigns to resume under --output-root"
        )
    config_root.mkdir(parents=True, exist_ok=True)
    _write_json(physics_path, profiles)
    paths = {name: [] for name in names}
    for name, seed, path, config, exists in configurations:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            _write_json(path, config)
        print(f"Configuration: {path}", flush=True)
        paths[name].append((seed, path, exists))
    if args.write_configs_only:
        return
    print(
        f"Running {len(names)} dataset(s), {len(args.seeds)} seed(s) and three models per campaign. "
        "Training is followed by complete-test metrics, plots and seed comparisons.",
        flush=True,
    )
    for name in names:
        selected = profiles[name]["metrics"]
        print(
            f"[{name}] Physical metrics: {', '.join(selected) if selected else 'disabled'}",
            flush=True,
        )
        reports = {}
        for seed, path, exists in paths[name]:
            reports[seed] = run_dataset(
                path,
                resume=args.resume and exists,
                device="cuda" if args.accelerator == "gpu" else "cpu",
                plot_count=args.plot_count,
                gif_stride=args.gif_stride,
                save_predictions=args.save_predictions,
                physical_metrics=profiles[name],
            )
            print(
                f"Saved {name} seed {seed} metrics and plots: {reports[seed]}",
                flush=True,
            )
        print(
            f"[{name}] Aggregating metrics and plots over {len(reports)} seed(s).",
            flush=True,
        )
        output = aggregate_seed_reports(reports, output_root / name / "evaluation")
        print(
            f"Saved seed-averaged {name} metrics and comparisons: {output}", flush=True
        )


if __name__ == "__main__":
    main()

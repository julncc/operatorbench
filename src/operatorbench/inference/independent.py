"""Evaluate saved models on independently generated grids and forecast horizons.

The selected problem folder supplies trained models and their settings. Datum
creates an independent test population at the requested resolution with enough
frames for the trained history and requested forecast steps. Results and plots
are saved in a new output folder.
"""

from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.sources.generated import generate
from datum.storage import save_records

from operatorbench.data.data_config import ForecastConfig
from operatorbench.data.trajectories import adapt_record
from operatorbench.inference.evaluation_metrics import summarize_forecasts
from operatorbench.inference.parameter_overrides import fixed_parameters
from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.inference.saved_models import (
    model_labels,
    saved_runs,
    selected_source_settings,
)
from operatorbench.models.model_config import build_model
from operatorbench.training.metrics import relative_l2_full, relative_l2_per_step
from operatorbench.utils import checked_output_path, file_sha256
from operatorbench.visualization import evaluation_plots
from operatorbench.visualization.experiment_plots import save_figure
from operatorbench.visualization.metric_plots import metric_comparison_figure


def _shared_settings(runs):
    """Require a common data source and history for meaningful comparisons."""
    first = runs[0][0]
    source = selected_source_settings(first)
    if source["source"]["kind"] != "generated":
        raise ValueError(
            "independent evaluation requires a generated source; "
            "Well data must use its official test membership through the runner"
        )
    identity = (
        source["name"],
        source["task"]["fields"],
        source["task"].get("static_fields", []),
        source["source"],
    )
    history = source["task"]["history"]
    for settings, directory, _ in runs[1:]:
        other = selected_source_settings(settings)
        other_identity = (
            other["name"],
            other["task"]["fields"],
            other["task"].get("static_fields", []),
            other["source"],
        )
        if other_identity != identity or other["task"]["history"] != history:
            raise ValueError(f"model uses different data or history: {directory}")
    return source, history


def _evaluation_source(
    source, *, grid_size, steps, history, seed, count, max_step, max_steps, solver_dt,
    solver_grid_size=None, diffusivity=None, wave_speed=None,
    principal_angle_degrees=None, speed_multiplier=None,
):
    """Copy the saved scientific settings and change only evaluation controls."""
    if source.get("kind") != "generated" or source.get("provider") != "datum":
        raise ValueError("independent evaluation requires a generated Datum source")
    if seed == source["generation_seed"]:
        raise ValueError(
            "evaluation seed must differ from the training-data generation seed"
        )
    parameters = fixed_parameters(
        source, diffusivity=diffusivity, wave_speed=wave_speed,
        principal_angle_degrees=principal_angle_degrees, speed_multiplier=speed_multiplier,
    )
    options = {**source, "parameters": parameters}
    parameters["N"] = grid_size
    if solver_grid_size is not None:
        if type(solver_grid_size) is not int or solver_grid_size < 1:
            raise ValueError("solver_grid_size must be a positive integer")
        # Older forced-flow and Kelvin–Helmholtz configurations may use these keys.
        parameters.pop("solve_N", None)
        parameters.pop("n_dns", None)
        parameters["solver_N"] = solver_grid_size
    parameters["T"] = history + steps
    for name, value in (
        ("max_step", max_step),
        ("max_steps", max_steps),
        ("solver_dt", solver_dt),
    ):
        if value is not None:
            parameters[name] = value
    options["generation_seed"] = seed
    options["n_records"] = count
    return options


def _check_independent(problem, records):
    """Compare generated groups with every group in the saved training population."""
    manifest = json.loads((problem / "data" / "manifest.json").read_text())
    original = {entry["group_id"] for entry in manifest["records"]}
    overlap = original.intersection(record.group_id for record in records)
    if overlap:
        raise ValueError(
            f"evaluation data shares a training-population group: {sorted(overlap)[0]}"
        )


def _load_model(settings, checkpoint_path, grid_size, device):
    """Restore learned weights and rebuild resolution-dependent layers."""
    name = settings["model"]["model"]
    parameters = deepcopy(settings["model"]["parameters"])
    if name in ("sno", "lsno"):
        parameters["train_grid_size"] = (
            parameters.get("train_grid_size") or parameters["grid_size"]
        )
        parameters["grid_size"] = grid_size
    model = build_model({"model": name, "parameters": parameters})
    return restore_prediction_model(
        model,
        checkpoint_path,
        device,
        normalization=settings["training"].get("normalization", "none"),
    )


def _predict(model, scale, trajectory, device):
    """Forecast in the model's training units and return physical-unit predictions."""
    static = (
        torch.from_numpy(trajectory.static_values)
        if trajectory.static_channels
        else None
    )
    prediction = predict_trajectory(
        model,
        device,
        torch.from_numpy(trajectory.values),
        len(trajectory.context),
        normalization_scale=scale,
        static_fields=static,
    )
    return prediction, trajectory.targets


def _evaluate_model(
    settings,
    checkpoint,
    records,
    fields,
    *,
    grid_size,
    history,
    steps,
    device,
    output,
    static_fields=(),
):
    """Save one model's predictions and return its per-trajectory errors."""
    print(f"Loading {settings['model']['model'].upper()}: {checkpoint}", flush=True)
    model, scale = _load_model(settings, checkpoint, grid_size, device)
    task = ForecastConfig(
        fields=fields,
        history=history,
        frames=history + steps,
        static_fields=static_fields,
    )
    output.mkdir(parents=True)
    errors, full_errors, predictions, references = [], [], [], []
    for index, record in enumerate(records):
        print(
            f"[{settings['model']['model']}] trajectory {index + 1}/{len(records)}",
            flush=True,
        )
        prediction, reference = _predict(
            model, scale, adapt_record(record, task), device
        )
        pred_tensor = torch.from_numpy(prediction).unsqueeze(0).to(torch.float64)
        ref_tensor = torch.from_numpy(reference).unsqueeze(0).to(torch.float64)
        errors.append(relative_l2_per_step(pred_tensor, ref_tensor).cpu().numpy())
        full_errors.append(float(relative_l2_full(pred_tensor, ref_tensor)))
        predictions.append(prediction[-1])
        references.append(reference[-1])
        np.save(output / f"trajectory-{index:04d}.npy", prediction, allow_pickle=False)
    stats = summarize_forecasts(errors, predictions, references)
    stats.update(
        full_relative_l2_mean=float(np.mean(full_errors)),
        full_relative_l2_std=float(np.std(full_errors)),
    )
    return stats, None if scale is None else scale.cpu().tolist(), full_errors


def _write_metrics(output, results, trajectory_rows):
    """Save reusable per-step and full-rollout results."""
    rows = []
    summary = {}
    for model, stats in results.items():
        for index, (mean, deviation) in enumerate(
            zip(stats["errors"], stats["error_std"])
        ):
            rows.append((model, index + 1, float(mean), float(deviation)))
        summary[model] = {
            key: float(value)
            for key, value in stats.items()
            if key not in ("errors", "error_std")
        }
    with (output / "per_step.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ("model", "forecast_step", "relative_l2_mean", "relative_l2_std")
        )
        writer.writerows(rows)
    with (output / "per_trajectory.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("group_id", "record_id", "model", "full_relative_l2"))
        writer.writerows(trajectory_rows)
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def evaluate(
    problem,
    fold,
    *,
    grid_size,
    steps,
    seed,
    count,
    output,
    workers=1,
    device="cpu",
    plot_count=5,
    gif_stride=5,
    max_step=None,
    max_steps=None,
    solver_dt=None,
    solver_grid_size=None,
    diffusivity=None,
    wave_speed=None,
    principal_angle_degrees=None,
    speed_multiplier=None,
):
    """Evaluate saved models on a new independent Datum population.

    ``steps`` counts forecast targets, so Datum generates history + steps saved
    frames. The training history and observation spacing stay unchanged. New
    test groups must be absent from the entire original population. Existing
    checkpoints supply normalization scales and trained-grid conventions.
    A fixed physical diffusivity, wave speed, tensor direction or Fourier
    advection speed multiplier sets that coefficient for every test trajectory.
    Equal seed and count at different coefficients give the same initial fields.
    Output is a new folder containing the data, predictions, metrics and plots.
    Well sources cannot generate independent populations; evaluate them through
    the experiment runner using their official test membership.
    """
    problem = Path(problem).resolve()
    output = checked_output_path(output, root=output, forbidden=[problem / "data"])
    for name, value, minimum in (
        ("fold", fold, 0),
        ("grid_size", grid_size, 2),
        ("steps", steps, 1),
        ("seed", seed, 0),
        ("count", count, 1),
        ("workers", workers, 1),
        ("plot_count", plot_count, 0),
        ("gif_stride", gif_stride, 1),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"evaluation output already exists: {output}")
    runs = saved_runs(problem, fold)
    case, history = _shared_settings(runs)
    source = _evaluation_source(
        case["source"],
        grid_size=grid_size,
        steps=steps,
        history=history,
        seed=seed,
        count=count,
        max_step=max_step,
        max_steps=max_steps,
        solver_dt=solver_dt,
        solver_grid_size=solver_grid_size,
        diffusivity=diffusivity,
        wave_speed=wave_speed,
        principal_angle_degrees=principal_angle_degrees,
        speed_multiplier=speed_multiplier,
    )
    options = dict(source)
    del options["kind"]
    config = GeneratedSourceConfig(**options)
    for settings, _, checkpoint in runs:
        model, scale = _load_model(settings, checkpoint, grid_size, "cpu")
        del model, scale
    print(
        f"Generating {count} independent test trajectories at {grid_size}x{grid_size} "
        f"with {history + steps} frames",
        flush=True,
    )
    records = generate(config, workers=workers)
    _check_independent(problem, records)
    output.mkdir(parents=True, exist_ok=False)
    save_records(records, output / "data", provenance={"role": "independent_test"})
    results, predictions, model_metadata = {}, {}, {}
    trajectory_rows = []
    for (settings, directory, checkpoint), (label, model_index) in zip(
        runs, model_labels(runs)
    ):
        name = settings["model"]["model"]
        prediction_path = output / "predictions" / f"{name}-{model_index}"
        stats, scale, full_errors = _evaluate_model(
            settings,
            checkpoint,
            records,
            case["task"]["fields"],
            grid_size=grid_size,
            history=history,
            steps=steps,
            device=device,
            output=prediction_path,
            static_fields=case["task"].get("static_fields", ()),
        )
        results[label] = stats
        trajectory_rows.extend(
            (record.group_id, record.record_id, label, error)
            for record, error in zip(records, full_errors, strict=True)
        )
        predictions[label] = prediction_path
        model_metadata[label] = {
            "run": str(directory),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
            "model": name,
            "training_parameters": settings["model"]["parameters"],
            "normalization_scale": scale,
            "predictions": str(prediction_path.relative_to(output)),
        }
    _write_metrics(output, results, trajectory_rows)
    task = ForecastConfig(
        fields=case["task"]["fields"], history=history, frames=history + steps
    )
    times = adapt_record(records[0], task).times
    plot_case = SimpleNamespace(name=case["name"], fold=fold, times=times)
    vorticity = source["problem"] in (
        "navier_stokes",
        "vortex_patches",
        "forced_navier_stokes",
    )
    figure = metric_comparison_figure(
        plot_case, results, count, steps, vorticity=vorticity
    )
    save_figure(figure, output / "plots" / "metrics.png")
    print(f"Generating field plots and GIFs (stride {gif_stride})", flush=True)
    evaluation_plots.save_field_plots(
        output,
        records,
        predictions,
        case["task"]["fields"],
        history,
        steps,
        min(plot_count, count),
        gif_stride,
    )
    metadata = {
        "problem": case["name"],
        "fold": fold,
        "source": source,
        "training_source": case["source"],
        "history": history,
        "forecast_steps": steps,
        "gif_stride": gif_stride,
        "grid_size": grid_size,
        "prediction_axes": ["forecast_step", "x", "y", "channel"],
        "prediction_units": "physical",
        "observation_times": times.tolist(),
        "models": model_metadata,
        "records": [
            {"record_id": record.record_id, "group_id": record.group_id}
            for record in records
        ],
    }
    (output / "evaluation.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    print(f"Evaluation saved in {output}", flush=True)
    return output

"""Evaluate saved models on independently generated grids and forecast horizons.

The selected problem folder supplies trained models and their settings. Datum
creates an independent test population at the requested resolution with enough
frames for the trained history and requested forecast steps. Results and plots
are saved in a new output folder.
"""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np
import torch

from datum.config import GeneratedSourceConfig
from datum.sources.generated import generate
from datum.storage import save_records
from .data_config import ForecastConfig
from .experiment_config import selected_case
from .losses import rollout
from .metrics import relative_l2_full, relative_l2_per_step
from .models import FNO2d, LSNO, SNO
from .normalization import denormalize, normalize
from .trajectories import adapt_record
from .visualization.experiment_plots import save_figure
from .visualization.model_comparison import _final_statistics, _plot, _saved_runs
from .visualization.rollout_plots import _display_values, plot_rollout_comparison


def _case(settings):
    """Return the saved source settings for this model's selected problem."""
    name = selected_case(settings).name
    return next(case for case in settings["data"]["cases"] if case["name"] == name)


def _shared_settings(runs):
    """Require a common data source and history for meaningful comparisons."""
    first = runs[0][0]
    source = _case(first)
    if source["source"]["kind"] != "generated":
        raise ValueError(
            "independent evaluation requires a generated source; "
            "Well data must use its official test membership through the runner"
        )
    identity = (
        source["name"], source["task"]["fields"],
        source["task"].get("static_fields", []), source["source"],
    )
    history = source["task"]["history"]
    for settings, directory, _ in runs[1:]:
        other = _case(settings)
        other_identity = (
            other["name"], other["task"]["fields"],
            other["task"].get("static_fields", []), other["source"],
        )
        if other_identity != identity or other["task"]["history"] != history:
            raise ValueError(f"model uses different data or history: {directory}")
    return source, history


def _evaluation_source(
    source, *, grid_size, steps, history, seed, count, max_step, max_steps, solver_dt
):
    """Copy the saved scientific settings and change only evaluation controls."""
    if source.get("kind") != "generated" or source.get("provider") != "datum":
        raise ValueError("independent evaluation requires a generated Datum source")
    if seed == source["generation_seed"]:
        raise ValueError(
            "evaluation seed must differ from the training-data generation seed"
        )
    options = deepcopy(source)
    parameters = options["parameters"]
    parameters["N"] = grid_size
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


def _checkpoint_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_model(settings, checkpoint_path, grid_size, device):
    """Restore learned weights and rebuild resolution-dependent layers."""
    name = settings["model"]["model"]
    parameters = deepcopy(settings["model"]["parameters"])
    if name in ("sno", "lsno"):
        parameters["train_grid_size"] = (
            parameters.get("train_grid_size") or parameters["grid_size"]
        )
        parameters["grid_size"] = grid_size
    model = {"fno": FNO2d, "sno": SNO, "lsno": LSNO}[name](**parameters)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    weights = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith("model.")
    }
    model.load_state_dict(weights)
    scale = state.get("normalization_scale")
    if settings["training"].get("normalization", "none") == "max_abs" and scale is None:
        raise ValueError(f"normalized model checkpoint has no scale: {checkpoint_path}")
    if scale is not None:
        scale = scale.to(device)
    return model.to(device).eval(), scale


def _predict(model, scale, trajectory, device):
    """Forecast in the model's training units and return physical-unit predictions."""
    context = torch.from_numpy(trajectory.context).unsqueeze(0).to(device)
    static = (
        torch.from_numpy(trajectory.static_values).unsqueeze(0).to(device)
        if trajectory.static_channels else None
    )
    with torch.inference_mode():
        if scale is not None:
            context = normalize(context, scale)
        prediction = rollout(
            model, context, len(trajectory.targets), static_fields=static,
        ).predictions
        if scale is not None:
            prediction = denormalize(prediction, scale)
    return prediction[0].cpu().numpy(), trajectory.targets


def _evaluate_model(
    settings,
    directory,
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
        fields=fields, history=history, frames=history + steps, static_fields=static_fields,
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
    errors = np.stack(errors)
    predictions = np.stack(predictions)
    references = np.stack(references)
    stats = _final_statistics(predictions, references)
    reference_squares = np.mean(references.astype(np.float64) ** 2, axis=(1, 2, 3))
    stats.update(
        errors=errors.mean(axis=0),
        error_std=errors.std(axis=0),
        reference_mean_square=float(reference_squares.mean()),
        reference_mean_square_std=float(reference_squares.std()),
        full_relative_l2_mean=float(np.mean(full_errors)),
        full_relative_l2_std=float(np.std(full_errors)),
    )
    return stats, None if scale is None else scale.cpu().tolist()


def _write_metrics(output, results):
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
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def _save_gif(reference, predictions, times, path, *, history, stride):
    """Animate sampled forecasts with their original step and observation time."""
    frames = list(range(0, len(reference), stride))
    if frames[-1] != len(reference) - 1:
        frames.append(len(reference) - 1)
    _, _, errors, error_limit = _display_values(reference, predictions, frames, True)
    low, high = float(reference.min()), float(reference.max())
    figure, axes = plot_rollout_comparison(
        reference, predictions, frames=[0], first_frame=history, show_error=True
    )
    numerical = axes[0, 0].images[0]
    numerical.set_clim(low, high)
    for row in range(1, len(predictions) + 1):
        axes[row, 0].images[0].set_clim(low, high)
        axes[row, 1].images[0].set_clim(-error_limit, error_limit)
    heading = figure.suptitle("")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".gif", delete=False
        ) as file:
            temporary = Path(file.name)
        with PillowWriter(fps=5).saving(figure, str(temporary), dpi=80) as writer:
            for position, step in enumerate(frames):
                numerical.set_data(reference[step])
                for row, (name, prediction) in enumerate(predictions.items(), start=1):
                    axes[row, 0].images[0].set_data(prediction[step])
                    axes[row, 1].images[0].set_data(errors[name][position])
                axes[0, 0].set_title(f"Field · step {step + 1}\nframe {history + step}")
                axes[0, 1].set_title(f"Error · step {step + 1}\nframe {history + step}")
                heading.set_text(f"Time {times[step]:.4g}")
                writer.grab_frame()
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _field_plots(
    output, records, predictions, fields, history, steps, count, gif_stride
):
    """Plot and animate numerical fields, predictions and signed errors."""
    task = ForecastConfig(fields=fields, history=history, frames=history + steps)
    for index, record in enumerate(records[:count]):
        trajectory = adapt_record(record, task)
        reference = trajectory.targets
        model_values = {
            name: np.load(path / f"trajectory-{index:04d}.npy", allow_pickle=False)
            for name, path in predictions.items()
        }
        for channel in range(reference.shape[-1]):
            channel_predictions = {
                name: values[..., channel] for name, values in model_values.items()
            }
            figure, _ = plot_rollout_comparison(
                reference[..., channel],
                channel_predictions,
                first_frame=history,
                show_error=True,
                title=f"Test trajectory {index + 1} · channel {channel}",
            )
            save_figure(
                figure,
                output / "plots" / f"trajectory-{index:04d}-channel-{channel:03d}.png",
            )
            times = trajectory.times[history:]
            _save_gif(
                reference[..., channel],
                channel_predictions,
                times,
                output
                / "plots"
                / "gifs"
                / "comparison"
                / f"trajectory-{index:04d}-channel-{channel:03d}.gif",
                history=history,
                stride=gif_stride,
            )
            for name, values in model_values.items():
                _save_gif(
                    reference[..., channel],
                    {name: values[..., channel]},
                    times,
                    output
                    / "plots"
                    / "gifs"
                    / predictions[name].name
                    / f"trajectory-{index:04d}-channel-{channel:03d}.gif",
                    history=history,
                    stride=gif_stride,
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
):
    """Evaluate saved models on a new independent Datum population.

    ``steps`` counts forecast targets, so Datum generates history + steps saved
    frames. The training history and observation spacing stay unchanged. New
    test groups must be absent from the entire original population. Existing
    checkpoints supply normalization scales and trained-grid conventions.
    Output is a new folder containing the data, predictions, metrics and plots.
    Well sources cannot generate independent populations; evaluate them through
    the experiment runner using their official test membership.
    """
    problem, output = Path(problem).resolve(), Path(output).resolve()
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
    runs = _saved_runs(problem, fold)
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
    models = Counter(settings["model"]["model"] for settings, _, _ in runs)
    indexes = Counter()
    results, predictions, model_metadata = {}, {}, {}
    for settings, directory, checkpoint in runs:
        name = settings["model"]["model"]
        indexes[name] += 1
        label = name.upper() + (f" {indexes[name]}" if models[name] > 1 else "")
        prediction_path = output / "predictions" / f"{name}-{indexes[name]}"
        stats, scale = _evaluate_model(
            settings,
            directory,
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
        predictions[label] = prediction_path
        model_metadata[label] = {
            "run": str(directory),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _checkpoint_hash(checkpoint),
            "model": name,
            "training_parameters": settings["model"]["parameters"],
            "normalization_scale": scale,
            "predictions": str(prediction_path.relative_to(output)),
        }
    _write_metrics(output, results)
    task = ForecastConfig(fields=case["task"]["fields"], history=history, frames=history + steps)
    times = adapt_record(records[0], task).times
    plot_case = SimpleNamespace(name=case["name"], fold=fold, times=times)
    vorticity = source["problem"] in (
        "navier_stokes",
        "vortex_patches",
        "forced_navier_stokes",
    )
    figure = _plot(plot_case, results, count, steps, vorticity=vorticity)
    save_figure(figure, output / "plots" / "metrics.png")
    print(f"Generating field plots and GIFs (stride {gif_stride})", flush=True)
    _field_plots(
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
    evaluate(
        args.problem,
        args.fold,
        grid_size=args.grid_size,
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

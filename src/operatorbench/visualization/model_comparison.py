"""Compare saved models on one problem's held-out trajectories.

Run with ``python -m operatorbench.visualization.model_comparison PROBLEM FOLD``.
The figure shows mean per-trajectory relative L2 by forecast step and final-step
field statistics. All statistics use physical units and the same test records.
"""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..losses import rollout
from ..case_data import check_case_paths, load_source_case, validate_snapshot
from ..data_config import parse_case_config
from ..metrics import relative_l2_per_step
from ..models import FNO2d, LSNO, SNO
from ..normalization import denormalize, normalize


def _saved_runs(problem, fold):
    """Find saved model configurations and checkpoints for a fold."""
    runs_directory = problem / "runs"
    if not runs_directory.is_dir():
        raise FileNotFoundError(f"missing runs directory: {runs_directory}")
    runs = []
    for directory in sorted(runs_directory.iterdir()):
        if not directory.is_dir() or not (directory / "config.json").is_file():
            continue
        settings = json.loads((directory / "config.json").read_text())
        if settings["run"]["fold"] != fold:
            continue
        checkpoints = sorted((directory / "checkpoints").glob("best-epoch=*.ckpt"))
        if not checkpoints:
            last = directory / "checkpoints" / "last.ckpt"
            if not last.is_file():
                print(f"Skipping {directory.name}: no checkpoint", flush=True)
                continue
            checkpoints = [last]
        if len(checkpoints) > 1:
            raise ValueError(f"more than one best checkpoint found in {directory}")
        runs.append((settings, directory, checkpoints[0]))
    if not runs:
        raise ValueError(f"no saved model checkpoints found for fold {fold} in {runs_directory}")
    return runs


def _test_data(problem, fold, settings, directory):
    """Restore authoritative saved membership using the supplied artifact folder."""
    case_name = settings["run"]["case"]
    selected = next(item for item in settings["data"]["cases"] if item["name"] == case_name)
    spec = replace(parse_case_config(selected), artifact_path=problem)
    snapshot = json.loads((directory / "data.json").read_text())
    return load_source_case(
        spec, fold, expected=snapshot, require_prepared=True,
    )


def _check_comparison_data(runs, case):
    """Require every model to declare the same saved task, roles and channel layout."""
    for settings, directory, _ in runs:
        name = settings["run"]["case"]
        selected = next(item for item in settings["data"]["cases"] if item["name"] == name)
        spec = replace(parse_case_config(selected), artifact_path=case.path)
        snapshot = json.loads((directory / "data.json").read_text())
        validate_snapshot(spec, case.fold, snapshot)
        if snapshot != case.snapshot:
            raise ValueError("models must use the same saved source, task, membership and layout")


def _load_model(settings, checkpoint_path, device):
    """Restore model weights and normalization from the checkpoint itself."""
    models = {"fno": FNO2d, "sno": SNO, "lsno": LSNO}
    specification = settings["model"]
    model = models[specification["model"]](**specification["parameters"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    weights = {name.removeprefix("model."): value
               for name, value in state.items() if name.startswith("model.")}
    model.load_state_dict(weights)
    scale = state.get("normalization_scale")
    if scale is not None:
        scale = scale.to(device)
    return model.to(device).eval(), scale


def _final_statistics(prediction, reference):
    """Return means and standard deviations of final-frame statistics by trajectory."""
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape or prediction.ndim != 4:
        raise ValueError("final predictions and references must match (trajectory, height, width, channel)")
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError("final predictions and references must be finite")
    true_peak = np.max(np.abs(reference), axis=(1, 2))
    if np.any(true_peak == 0):
        raise ValueError("peak ratio is undefined for an all-zero reference frame")
    predicted_peak = np.max(np.abs(prediction), axis=(1, 2))
    squares = np.mean(prediction ** 2, axis=(1, 2, 3))
    ratios = np.mean(predicted_peak / true_peak, axis=1)
    return {
        "mean_square": float(np.mean(squares)),
        "mean_square_std": float(np.std(squares)),
        "peak_ratio": float(np.mean(ratios)),
        "peak_ratio_std": float(np.std(ratios)),
    }


def _evaluate_model(settings, directory, checkpoint, case, steps, count, device):
    """Evaluate one best checkpoint without storing full predicted trajectories."""
    print(f"Loading {checkpoint}", flush=True)
    model, scale = _load_model(settings, checkpoint, device)
    errors = []
    final_predictions = []
    final_references = []
    for index in range(count):
        print(f"[{directory.name}] test trajectory {index + 1}/{count}", flush=True)
        trajectory, static_fields = case.trajectory("test", index)
        trajectory = trajectory[:case.history + steps]
        context = trajectory[:case.history].unsqueeze(0).to(device)
        static = None if static_fields is None else static_fields.unsqueeze(0).to(device)
        with torch.inference_mode():
            if scale is not None:
                context = normalize(context, scale)
            prediction = rollout(model, context, steps, static_fields=static).predictions
            if scale is not None:
                prediction = denormalize(prediction, scale)
        prediction = prediction[0].cpu().numpy()
        reference = trajectory[case.history:].numpy()
        pred_tensor = torch.from_numpy(prediction).to(torch.float64).unsqueeze(0)
        ref_tensor = torch.from_numpy(reference).to(torch.float64).unsqueeze(0)
        errors.append(relative_l2_per_step(pred_tensor, ref_tensor).numpy())
        final_predictions.append(prediction[-1])
        final_references.append(reference[-1])
    final_predictions = np.stack(final_predictions)
    final_references = np.stack(final_references)
    stats = _final_statistics(final_predictions, final_references)
    reference_squares = np.mean(final_references.astype(np.float64) ** 2, axis=(1, 2, 3))
    stats["reference_mean_square"] = float(np.mean(reference_squares))
    stats["reference_mean_square_std"] = float(np.std(reference_squares))
    errors = np.stack(errors)
    stats["errors"] = np.mean(errors, axis=0)
    stats["error_std"] = np.std(errors, axis=0)
    return stats


def _plot(case, results, count, steps, *, vorticity):
    """Plot averaged errors and final-step statistics for one fold."""
    figure, (axis, table_axis) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]},
    )
    figure.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.20, wspace=0.26)
    ink = "#273449"
    muted = "#68778a"
    colors = {"FNO": "#4069aa", "LSNO": "#08867f", "SNO": "#c7783f"}
    fallback = ("#8a69ab", "#bd5b6c", "#4787a8", "#758c49")
    model_colors = {}
    positions = np.unique(np.append(np.arange(0, steps, max(1, steps // 10)), steps - 1))
    for index, (label, stats) in enumerate(results.items()):
        color = colors.get(label.split()[0], fallback[index % len(fallback)])
        model_colors[label] = color
        axis.plot(
            np.arange(1, steps + 1), 100 * stats["errors"], label=label,
            color=color, linewidth=2.2, marker="o", markersize=3.5,
            markevery=positions.tolist(),
        )
        mean = stats["errors"][positions]
        deviation = stats["error_std"][positions]
        axis.errorbar(
            positions + 1, 100 * mean,
            yerr=100 * np.stack((np.minimum(mean, deviation), deviation)), fmt="none", color=color,
            alpha=0.5, elinewidth=1, capsize=2, label="_nolegend_",
        )
    step_label = "Autoregressive step"
    if case.times is not None:
        spacing = np.diff(case.times)
        if len(spacing) and np.allclose(spacing, spacing[0], rtol=1e-7, atol=1e-12):
            step_label = f"Autoregressive step (Δt = {spacing[0]:g})"
    figure.text(0.07, 0.95, case.name.replace("_", " ").title(),
                fontsize=19, fontweight="bold", color=ink, va="top")
    figure.text(0.07, 0.87, f"Fold {case.fold}  ·  {count} test trajectories",
                fontsize=10.5, color=muted, va="top")
    figure.text(0.07, 0.035, "Error bars: ±1 standard deviation across trajectories (lower bound at zero)",
                fontsize=9, color=muted)
    axis.set_title("Rollout error", loc="left", fontsize=12, fontweight="bold", color=ink, pad=14)
    axis.set_xlabel(step_label, fontsize=10, color=ink, labelpad=9)
    axis.set_ylabel("Mean relative L2 error (%)", fontsize=10, color=ink, labelpad=9)
    axis.set_ylim(bottom=0)
    axis.set_axisbelow(True)
    axis.yaxis.grid(True, color="#e3e9ef", linewidth=0.8)
    axis.tick_params(colors=muted, labelsize=9, length=0, pad=6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c9d2dd")
    axis.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink)
    table_axis.axis("off")
    table_axis.set_title("Test metrics", loc="left", fontsize=12, fontweight="bold", color=ink, pad=14)
    first = next(iter(results.values()))
    if vorticity:
        square_label = "Enstrophy ½ mean(ω²)"
        reference_square = first["reference_mean_square"] / 2
        reference_square_std = first["reference_mean_square_std"] / 2
        square_factor = 0.5
    else:
        square_label = "Mean squared field"
        reference_square = first["reference_mean_square"]
        reference_square_std = first["reference_mean_square_std"]
        square_factor = 1.0
    rows = (
        ("One-step relative L2", lambda s: f"{100 * s['errors'][0]:.2f} ± {100 * s['error_std'][0]:.2f}%"),
        (f"{steps}-step relative L2", lambda s: f"{100 * s['errors'][-1]:.2f} ± {100 * s['error_std'][-1]:.2f}%"),
        (square_label, lambda s: f"{square_factor * s['mean_square']:.3e}\n± {square_factor * s['mean_square_std']:.2e}"),
        ("Peak / reference peak", lambda s: f"{s['peak_ratio']:.3f} ± {s['peak_ratio_std']:.3f}"),
    )
    table_axis.text(0, 0.94, "METRIC · MEAN ± SD", transform=table_axis.transAxes,
                    fontsize=9, fontweight="bold", color=muted)
    positions = np.linspace(0.56, 0.96, len(results)) if len(results) > 1 else [0.78]
    text_size = 8.5 if len(results) <= 3 else 7.5
    for position, label in zip(positions, results):
        table_axis.text(position, 0.94, label, transform=table_axis.transAxes,
                        ha="center", fontsize=text_size, fontweight="bold", color=model_colors[label])
    for index, (label, value) in enumerate(rows):
        y = 0.76 - index * 0.19
        table_axis.plot([0, 1], [y + 0.105, y + 0.105], transform=table_axis.transAxes,
                        color="#e3e9ef", linewidth=0.8)
        table_axis.text(0, y, label, transform=table_axis.transAxes,
                        va="center", fontsize=9.5, color=ink)
        for position, stats in zip(positions, results.values()):
            table_axis.text(position, y, value(stats), transform=table_axis.transAxes,
                            ha="center", va="center", fontsize=text_size, color=ink)
    reference_name = "enstrophy" if vorticity else "mean square"
    table_axis.text(0, -0.04, f"Final frame · reference {reference_name}: {reference_square:.3e} ± {reference_square_std:.2e}",
                    transform=table_axis.transAxes, fontsize=9, color=muted)
    return figure


def compare(problem, fold, *, output=None, device="cpu", steps=None, count=None):
    """Compare saved models using test records in the supplied problem folder."""
    problem = Path(problem).resolve()
    if not isinstance(fold, int) or isinstance(fold, bool) or fold < 0:
        raise ValueError("fold must be a nonnegative integer")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    runs = _saved_runs(problem, fold)
    case = _test_data(problem, fold, runs[0][0], runs[0][1])
    _check_comparison_data(runs, case)
    output = Path(output) if output is not None else problem / "comparisons" / f"fold-{fold}-metrics.png"
    check_case_paths(replace(case.spec, artifact_path=output.absolute()))
    available_steps = case.spec.task.frames - case.history
    available_count = case.role_count("test")
    steps = available_steps if steps is None else steps
    count = available_count if count is None else count
    for name, value, maximum in (("steps", steps, available_steps), ("count", count, available_count)):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    results = {}
    model_counts = Counter(settings["model"]["model"] for settings, _, _ in runs)
    model_indexes = Counter()
    for settings, directory, checkpoint in runs:
        name = settings["model"]["model"]
        model_indexes[name] += 1
        label = name.upper()
        if model_counts[name] > 1:
            label += f" {model_indexes[name]}"
        print(f"[problem={case.name} fold={fold} model={label}] Evaluating {directory.name}", flush=True)
        results[label] = _evaluate_model(settings, directory, checkpoint, case, steps, count, device)
    problem_type = case.snapshot["source"].get("problem")
    vorticity = problem_type in ("navier_stokes", "vortex_patches", "forced_navier_stokes")
    description = SimpleNamespace(
        name=case.name, fold=case.fold,
        times=None if case.eager is None else case.eager.times,
    )
    figure = _plot(description, results, count, steps, vorticity=vorticity)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)
    print(f"Saved comparison: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path, help="prepared problem directory")
    parser.add_argument("fold", type=int, help="zero-based fold")
    parser.add_argument("--output", type=Path, help="output PNG path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, help="number of forecast steps (default: all)")
    parser.add_argument("--count", type=int, help="number of test trajectories (default: all)")
    args = parser.parse_args()
    compare(args.problem, args.fold, output=args.output, device=args.device, steps=args.steps, count=args.count)


if __name__ == "__main__":
    main()

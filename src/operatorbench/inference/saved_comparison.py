"""Evaluate saved models on common held-out trajectories and render a comparison.

Run with ``python -m operatorbench.comparison PROBLEM FOLD``. The saved
source membership defines the test population; reported metrics use physical
units and give equal weight to each trajectory.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch

from operatorbench.data.case_data import check_case_paths
from operatorbench.inference.evaluation_metrics import summarize_forecasts
from operatorbench.inference.prediction import (
    predict_trajectory,
    restore_prediction_model,
)
from operatorbench.inference.saved_models import (
    check_comparison_data,
    load_saved_test_case,
    model_labels,
    saved_runs,
)
from operatorbench.models.model_config import build_model
from operatorbench.training.metrics import relative_l2_per_step
from operatorbench.utils import atomic_output, checked_output_path
from operatorbench.visualization.metric_plots import metric_comparison_figure


def _evaluate_model(settings, directory, checkpoint, case, steps, count, device):
    """Evaluate one best checkpoint without storing full predicted trajectories."""
    print(f"Loading {checkpoint}", flush=True)
    model, scale = restore_prediction_model(
        build_model(settings["model"]),
        checkpoint,
        device,
        normalization=settings["training"].get("normalization", "none"),
    )
    errors = []
    final_predictions = []
    final_references = []
    for index in range(count):
        print(f"[{directory.name}] test trajectory {index + 1}/{count}", flush=True)
        trajectory, static_fields = case.trajectory("test", index)
        trajectory = trajectory[: case.history + steps]
        prediction = predict_trajectory(
            model,
            device,
            trajectory,
            case.history,
            normalization_scale=scale,
            static_fields=static_fields,
        )
        reference = trajectory[case.history :].numpy()
        pred_tensor = torch.from_numpy(prediction).to(torch.float64).unsqueeze(0)
        ref_tensor = torch.from_numpy(reference).to(torch.float64).unsqueeze(0)
        errors.append(relative_l2_per_step(pred_tensor, ref_tensor).numpy())
        final_predictions.append(prediction[-1])
        final_references.append(reference[-1])
    return summarize_forecasts(errors, final_predictions, final_references)


def compare(problem, fold, *, output=None, device="cpu", steps=None, count=None):
    """Compare saved models using test records in the supplied problem folder."""
    problem = checked_output_path(problem, root=problem)
    if not isinstance(fold, int) or isinstance(fold, bool) or fold < 0:
        raise ValueError("fold must be a nonnegative integer")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    runs = saved_runs(problem, fold)
    case = load_saved_test_case(problem, fold, runs[0][0], runs[0][1])
    check_comparison_data(runs, case)
    output = (
        Path(output)
        if output is not None
        else problem / "comparisons" / f"fold-{fold}-metrics.png"
    )
    check_case_paths(replace(case.spec, artifact_path=output.absolute()))
    raw_paths = [
        Path(source_case["source"]["data_path"])
        for source_case in runs[0][0]["data"]["cases"]
        if source_case["source"]["provider"] == "the_well"
    ]
    output = checked_output_path(output, root=output, forbidden=raw_paths)
    available_steps = case.spec.task.frames - case.history
    available_count = case.role_count("test")
    steps = available_steps if steps is None else steps
    count = available_count if count is None else count
    for name, value, maximum in (
        ("steps", steps, available_steps),
        ("count", count, available_count),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 1 <= value <= maximum
        ):
            raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    results = {}
    for (settings, directory, checkpoint), (label, _) in zip(runs, model_labels(runs)):
        print(
            f"[problem={case.name} fold={fold} model={label}] Evaluating {directory.name}",
            flush=True,
        )
        results[label] = _evaluate_model(
            settings, directory, checkpoint, case, steps, count, device
        )
    problem_type = case.snapshot["source"].get("problem")
    vorticity = problem_type in (
        "navier_stokes",
        "vortex_patches",
        "forced_navier_stokes",
    )
    description = SimpleNamespace(
        name=case.name,
        fold=case.fold,
        times=None if case.eager is None else case.eager.times,
    )
    figure = metric_comparison_figure(
        description, results, count, steps, vorticity=vorticity
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with atomic_output(output) as temporary:
            figure.savefig(temporary, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)
    print(f"Saved comparison: {output}", flush=True)
    return output

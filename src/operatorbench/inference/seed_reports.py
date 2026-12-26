"""Aggregate explicit repeated Well runs without pooling seeds and trajectories.

Scalar metrics first average test trajectories within each seed, then report the
mean and population standard deviation across seeds. Rollout curves first average
each trajectory's errors across seeds, then show the mean and population standard
deviation across trajectories. A separate curve records variation of seed means.
Only saved reports, trajectory-by-step error matrices and epoch logs are read.
"""

from collections.abc import Mapping
from copy import deepcopy
import csv
import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.data.case_data import validate_snapshot
from operatorbench.experiments.experiment_config import load_experiment, selected_case
from operatorbench.inference.physical_reports import (
    aggregate_physics,
    check_physics_alignment,
    physical_comparison_plots,
    validate_physics,
    write_physics_arrays,
)
from operatorbench.utils import (
    atomic_output,
    checked_output_path,
    check_output_tree,
    read_json,
)
from operatorbench.visualization.experiment_plots import (
    JOINT_LOSS_METRICS,
    PRETRAINING_METRICS,
    save_figure,
)
from operatorbench.visualization.run_plots import loss_series

_MODELS = ("FNO", "SNO", "LSNO")
_SCALARS = {
    "full_relative_l2": "full_relative_l2_mean",
    "l1": "l1_mean",
    "l2": "l2_mean",
    "mean_square": "mean_square",
    "reference_mean_square": "reference_mean_square",
    "peak_ratio": "peak_ratio",
}
_LOSSES = {**JOINT_LOSS_METRICS, **PRETRAINING_METRICS}
_COLORS = {"FNO": "#4069aa", "SNO": "#c7783f", "LSNO": "#08867f"}


def _nonnegative(values, context):
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError(f"{context} must contain finite nonnegative values")
    return array


def _same_experiment(settings):
    experiment = deepcopy(settings)
    del experiment["run"]["seed"]
    for case in experiment["data"]["cases"]:
        del case["artifact_path"]
    return experiment


def _report_run(report, label, seed, expected_snapshot, expected_experiment):
    """Validate one run's declared seed, forecast, source and ordered identities."""
    directory = Path(report["run_directory"])
    if read_json(directory / "run.json").get("status") != "completed":
        raise ValueError(
            f"seed aggregation requires a completed model run: {directory}"
        )
    settings = load_experiment(directory / "config.json")
    if (
        settings["run"]["seed"],
        settings["model"]["model"].upper(),
        settings["run"]["test_checkpoint"],
    ) != (seed, label, "best"):
        raise ValueError(f"seed/model/best-checkpoint selection differs: {directory}")
    comparable = _same_experiment(settings)
    if expected_experiment is not None and comparable != expected_experiment:
        raise ValueError(
            f"experiment settings differ between seeds for {label}: {directory}"
        )
    snapshot = read_json(directory / "data.json")
    spec = selected_case(settings)
    validate_snapshot(spec, settings["run"]["fold"], snapshot)
    if expected_snapshot is not None and snapshot != expected_snapshot:
        raise ValueError(f"saved source/task/membership/layout differs: {directory}")
    summary = read_json(directory / "evaluation" / "metrics.json")
    if summary != {
        key: value for key, value in report.items() if key != "run_directory"
    }:
        raise ValueError(f"campaign and model reports differ: {directory}")
    count = len(snapshot["membership"]["test"])
    steps = snapshot["layout"]["shape"][0] - snapshot["task"]["history"]
    if type(summary["seed"]) is not int or (
        summary["seed"],
        summary["model"],
        summary["dataset"],
        summary["trajectories"],
        summary["history"],
        summary["forecast_steps"],
    ) != (seed, label, spec.name, count, snapshot["task"]["history"], steps):
        raise ValueError(f"report seed or forecast task differs: {directory}")
    if summary.get("prediction_units") != "physical":
        raise ValueError(f"report predictions must use physical units: {directory}")
    with (directory / "evaluation" / "per_trajectory.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    identities = [
        (str(i), ref["record_id"], ref["group_id"])
        for i, ref in enumerate(snapshot["membership"]["test"])
    ]
    if [
        (row["test_index"], row["record_id"], row["group_id"]) for row in rows
    ] != identities:
        raise ValueError(f"ordered test identities differ: {directory}")
    errors = np.load(
        directory / "evaluation" / "per_trajectory_step_errors.npy", allow_pickle=False
    )
    if (
        errors.dtype != np.float64
        or errors.shape != (count, steps)
        or not count
        or not steps
    ):
        raise ValueError(
            f"error matrix must be float64 with shape ({count}, {steps}): {directory}"
        )
    _nonnegative(errors, f"rollout errors in {directory}")
    for key, expected in (
        ("relative_l2_per_step_mean", errors.mean(axis=0)),
        ("relative_l2_per_step_std", errors.std(axis=0)),
    ):
        values = _nonnegative(summary[key], f"{key} in {directory}")
        if values.shape != (steps,) or not np.allclose(
            values, expected, rtol=1e-12, atol=1e-14
        ):
            raise ValueError(
                f"saved {key} does not match trajectory errors: {directory}"
            )
    for metric, key in _SCALARS.items():
        value = _nonnegative(summary[key], f"{key} in {directory}")
        if value.ndim:
            raise ValueError(f"{key} must be scalar: {directory}")
        if metric in ("full_relative_l2", "l1", "l2"):
            column = "relative_l2_full" if metric == "full_relative_l2" else metric
            actual = _nonnegative(
                [float(row[column]) for row in rows], f"{column} in {directory}"
            )
            if not np.isclose(value, actual.mean(), rtol=1e-12, atol=1e-14):
                raise ValueError(
                    f"saved {key} does not match trajectory metrics: {directory}"
                )
    physical = summary.get("physical_metrics")
    physical_arrays = {}
    if "physical_metrics" in summary:
        if (
            not isinstance(physical, Mapping)
            or not isinstance(physical.get("selection"), Mapping)
            or physical["selection"].get("dataset")
            != snapshot["source"]["dataset_name"]
        ):
            raise ValueError(
                f"physical metric profile dataset differs from the saved source: {directory}"
            )
        with np.load(
            directory / "evaluation" / "physical_metrics.npz", allow_pickle=False
        ) as archive:
            physical_arrays = {name: archive[name] for name in archive.files}
        validate_physics(physical, physical_arrays, count=count, steps=steps)
    losses = loss_series(directory)
    if bool(losses["pretrain/loss"]) != settings["pretraining"]["enabled"]:
        raise ValueError(
            f"pretraining metrics disagree with the enabled stage in {directory}"
        )
    return snapshot, comparable, summary, errors, losses, physical_arrays


def _output_path(path, raw_paths, report_paths):
    target = path.resolve()
    for raw in raw_paths:
        if target.is_relative_to(raw) or raw.is_relative_to(target):
            raise ValueError(f"aggregate output must not overlap raw Well data: {path}")
    for report in report_paths:
        if target.is_relative_to(report):
            raise ValueError(
                f"aggregate output must not be inside an input seed or model report: {path}"
            )
    return checked_output_path(path, root=path)


def _csv(path, columns, rows):
    with atomic_output(path) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def _rollout_figure(models, dataset, count, seeds):
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for label, result in models.items():
        mean = np.asarray(result["relative_l2_per_step_mean"])
        deviation = np.asarray(result["relative_l2_per_step_trajectory_std"])
        steps = np.arange(1, len(mean) + 1)
        positions = np.unique(
            np.append(
                np.arange(0, len(mean), max(1, len(mean) // 10)),
                len(mean) - 1,
            )
        )
        color = _COLORS[label]
        axis.plot(
            steps,
            100 * mean,
            label=label,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            markevery=positions.tolist(),
        )
        sampled_mean = mean[positions]
        sampled_deviation = deviation[positions]
        axis.errorbar(
            steps[positions],
            100 * sampled_mean,
            yerr=100
            * np.stack(
                (np.minimum(sampled_mean, sampled_deviation), sampled_deviation)
            ),
            fmt="none",
            color=color,
            alpha=0.5,
            elinewidth=1,
            capsize=2,
        )
    axis.set(
        xlabel="Autoregressive step",
        ylabel="Mean relative L2 error (%)",
        title=f"{dataset} · {count} test trajectories · {len(seeds)} seeds",
    )
    axis.set_ylim(bottom=0)
    axis.set_axisbelow(True)
    axis.yaxis.grid(True, color="#e3e9ef", linewidth=0.8)
    axis.tick_params(colors="#68778a", labelsize=9, length=0, pad=6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c9d2dd")
    axis.legend(loc="upper left", frameon=False, fontsize=9)
    figure.supxlabel(
        "Error bars: ±1 SD across test trajectories after averaging each trajectory over seeds\n"
        "Lower bound clipped at zero",
        fontsize=9,
        color="#68778a",
    )
    return figure


def _metric_descriptions(physical):
    descriptions = {
        metric: (metric.replace("_", " "), "")
        for metric in (
            "full_relative_l2",
            "one_step_relative_l2",
            "final_step_relative_l2",
            "l1",
            "l2",
            "mean_square",
            "reference_mean_square",
            "peak_ratio",
        )
    }
    if physical is not None:
        for name, descriptor in physical["metrics"].items():
            for reduction in ("final", "rollout"):
                descriptions[f"physical_{name}_{reduction}_error"] = (
                    f"{descriptor['label']}: {reduction} {descriptor['error_label']}",
                    descriptor["error_unit"],
                )
    return descriptions


def _metric_table(models, dataset, seeds):
    descriptions = _metric_descriptions(
        next(iter(models.values())).get("physical_metrics")
    )
    labels = {
        metric: fill(f"{label} [{unit}]" if unit else label, 62)
        for metric, (label, unit) in descriptions.items()
    }
    line_counts = [label.count("\n") + 1 for label in labels.values()]
    figure, axis = plt.subplots(
        figsize=(12, max(4, 1 + sum(line_counts) * 0.25)), layout="constrained"
    )
    axis.axis("off")
    rows = []
    for metric, label in labels.items():
        rows.append(
            [
                label,
                *[
                    f"{result['metrics'][metric]['mean']:.4g} ± {result['metrics'][metric]['seed_std']:.3g}"
                    for result in models.values()
                ],
            ]
        )
    table = axis.table(
        cellText=rows,
        colLabels=["Metric", *models],
        bbox=[0, 0, 1, 0.94],
        cellLoc="center",
        colWidths=[0.52, *[0.48 / len(models)] * len(models)],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for row, count in enumerate(line_counts, start=1):
        for column in range(len(models) + 1):
            cell = table[row, column]
            cell.set_height(cell.get_height() * count)
    axis.set_title(
        f"{dataset} · test metrics, mean ± SD across {len(seeds)} seed means"
    )
    return figure


def _loss_figure(loss_rows, metrics, epoch_label):
    """Compare recorded epoch means and population SDs across seeds."""
    figure, axes = plt.subplots(1, len(metrics), figsize=(16, 4), layout="constrained")
    for axis, (metric, title) in zip(axes, metrics.items()):
        for label in _MODELS:
            rows = [
                row
                for row in loss_rows
                if row["metric"] == metric and row["model"] == label
            ]
            if not rows:
                continue
            epochs = np.array([row["epoch"] for row in rows])
            mean = np.array([row["mean"] for row in rows])
            std = np.array([row["seed_std"] for row in rows])
            axis.plot(epochs, mean, label=label, color=_COLORS[label])
            axis.fill_between(
                epochs, mean - std, mean + std, color=_COLORS[label], alpha=0.18
            )
        axis.set(title=title, xlabel=epoch_label)
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.supxlabel("Ribbons: ±1 standard deviation across seeds", fontsize=9)
    return figure


def aggregate_seed_reports(seed_reports, output):
    """Aggregate all three models from explicit seed -> campaign/evaluation paths.

    Only the supplied seeds enter the result. Reports must use identical settings
    apart from seed and artifact paths, and identical ordered official membership.
    Population SD uses ddof=0, including zero seed SD for a single seed.
    """
    if not isinstance(seed_reports, Mapping) or not seed_reports:
        raise ValueError(
            "seed_reports must be a nonempty explicit seed-to-report mapping"
        )
    seeds = list(seed_reports)
    for seed in seeds:
        if (
            not isinstance(seed, int)
            or isinstance(seed, bool)
            or not 0 <= seed <= 2**32 - 1
        ):
            raise ValueError(
                "report seeds must be Python integers between 0 and 4294967295"
            )
    reports = {}
    for seed, path in seed_reports.items():
        report = read_json(Path(path) / "metrics.json")
        if (
            type(report.get("seed")) is not int
            or report["seed"] != seed
            or tuple(report.get("models", {})) != _MODELS
        ):
            raise ValueError(
                f"report must contain the declared seed and ordered FNO/SNO/LSNO models: {path}"
            )
        reports[seed] = report
    snapshot, raw_paths, models, experiments, loss_axes = None, set(), {}, {}, {}
    metric_rows, seed_metric_rows, step_rows, loss_rows = [], [], [], []
    mean_matrices, reference_square = {}, None
    physical_matrices, physical_reference = {}, None
    physical_selected = None
    for label in _MODELS:
        error_sum, seed_curves, scalar_values, loss_values = None, [], {}, {}
        physical_summaries, physical_arrays = [], []
        for seed in seeds:
            current, comparable, summary, errors, losses, physics_arrays = _report_run(
                reports[seed]["models"][label],
                label,
                seed,
                snapshot,
                experiments.get(label),
            )
            snapshot = current
            experiments[label] = comparable
            if snapshot["source"]["provider"] != "the_well":
                raise ValueError("seed reports require an external Well source")
            raw_paths.add(Path(snapshot["source"]["data_path"]).resolve())
            if (
                reference_square is not None
                and summary["reference_mean_square"] != reference_square
            ):
                raise ValueError(
                    f"reference mean square differs between fixed-source reports: seed {seed}, {label}"
                )
            reference_square = summary["reference_mean_square"]
            report = reports[seed]
            for key in ("dataset", "trajectories", "history", "forecast_steps"):
                if report[key] != summary[key]:
                    raise ValueError(
                        f"campaign {key} differs from its model report for seed {seed}"
                    )
            error_sum = errors.copy() if error_sum is None else error_sum + errors
            seed_curves.append(errors.mean(axis=0))
            values = {metric: float(summary[key]) for metric, key in _SCALARS.items()}
            values.update(
                one_step_relative_l2=float(seed_curves[-1][0]),
                final_step_relative_l2=float(seed_curves[-1][-1]),
            )
            physics = summary.get("physical_metrics")
            selected = physics is not None
            if physical_selected is None:
                physical_selected = selected
            elif physical_selected != selected:
                raise ValueError(
                    "physical metric selection differs between seeds or models"
                )
            if physics is not None:
                if physical_reference is None:
                    physical_reference = (physics, physics_arrays)
                else:
                    check_physics_alignment(
                        physics, physics_arrays, *physical_reference
                    )
                for name, metric in physics["metrics"].items():
                    for reduction in ("final", "rollout"):
                        values[f"physical_{name}_{reduction}_error"] = float(
                            metric[f"{reduction}_error_mean"]
                        )
            physical_summaries.append(physics)
            physical_arrays.append(physics_arrays)
            descriptions = _metric_descriptions(physics)
            for metric, value in values.items():
                scalar_values.setdefault(metric, []).append(value)
                description, unit = descriptions[metric]
                seed_metric_rows.append(
                    {
                        "model": label,
                        "seed": seed,
                        "metric": metric,
                        "label": description,
                        "unit": unit,
                        "value": value,
                    }
                )
            for metric in _LOSSES:
                points = sorted(losses[metric].items())
                if metric in PRETRAINING_METRICS and not points:
                    continue
                epochs = [epoch for epoch, _ in points]
                if not epochs or metric in loss_axes and epochs != loss_axes[metric]:
                    raise ValueError(
                        f"loss epoch axes differ for {label}, seed {seed}, metric {metric}"
                    )
                loss_axes[metric] = epochs
                loss_values.setdefault(metric, []).append(
                    _nonnegative(
                        [value for _, value in points],
                        f"{metric} for {label}, seed {seed}",
                    )
                )
        means = error_sum / len(seeds)
        mean_matrices[label] = means
        result = {
            "metrics": {},
            "relative_l2_per_step_mean": means.mean(axis=0).tolist(),
            "relative_l2_per_step_trajectory_std": means.std(axis=0).tolist(),
            "relative_l2_per_step_seed_std": np.std(seed_curves, axis=0).tolist(),
        }
        physics, physics_arrays = aggregate_physics(physical_summaries, physical_arrays)
        if physics is not None:
            result["physical_metrics"] = physics
            physical_matrices[label] = physics_arrays
        descriptions = _metric_descriptions(physics)
        for metric, values in scalar_values.items():
            result["metrics"][metric] = {
                "mean": float(np.mean(values)),
                "seed_std": float(np.std(values)),
            }
            description, unit = descriptions[metric]
            metric_rows.append(
                {
                    "model": label,
                    "metric": metric,
                    "label": description,
                    "unit": unit,
                    **result["metrics"][metric],
                }
            )
        for step in range(means.shape[1]):
            step_rows.append(
                {
                    "model": label,
                    "forecast_step": step + 1,
                    "relative_l2_mean": result["relative_l2_per_step_mean"][step],
                    "trajectory_std": result["relative_l2_per_step_trajectory_std"][
                        step
                    ],
                    "seed_std": result["relative_l2_per_step_seed_std"][step],
                }
            )
        for metric, values in loss_values.items():
            for epoch, mean, std in zip(
                loss_axes[metric], np.mean(values, axis=0), np.std(values, axis=0)
            ):
                loss_rows.append(
                    {
                        "model": label,
                        "metric": metric,
                        "epoch": epoch,
                        "mean": float(mean),
                        "seed_std": float(std),
                    }
                )
        models[label] = result
    first = reports[seeds[0]]
    aggregate = {
        "schema": 1,
        "dataset": first["dataset"],
        "seeds": seeds,
        "trajectories": first["trajectories"],
        "history": first["history"],
        "forecast_steps": first["forecast_steps"],
        "standard_deviation_ddof": 0,
        "scalar_reduction": "Mean and SD across seed-level test-trajectory means; seeds have equal weight.",
        "rollout_reduction": "Average each trajectory's errors over seeds, then mean and SD over test trajectories.",
        "seed_curve_reduction": "SD across each seed's test-trajectory mean error curve.",
        "models": models,
    }
    report_paths = {Path(path).resolve() for path in seed_reports.values()}
    report_paths.update(
        (Path(report["run_directory"]) / "evaluation").resolve()
        for campaign in reports.values()
        for report in campaign["models"].values()
    )
    output = _output_path(Path(output), raw_paths, report_paths)
    filenames = [
        "metrics.json",
        "metrics.csv",
        "per_seed_metrics.csv",
        "per_step.csv",
        "loss_curves.csv",
        "rollout.png",
        "metrics.png",
        "loss.png",
        "pretraining.png",
        "physics/manifest.json",
    ]
    filenames.extend(
        f"{label.lower()}-{suffix}"
        for label in _MODELS
        for suffix in ("rollout.png", "per_trajectory_step_errors_mean.npy")
    )
    filenames.extend(f"{label.lower()}-physical_metrics.npz" for label in _MODELS)
    if physical_selected:
        filenames.extend(
            f"physics/{name}.png" for name in physical_reference[0]["metrics"]
        )
    for name in filenames:
        _output_path(output / name, raw_paths, report_paths)
    check_output_tree(output, forbidden=raw_paths)
    output.mkdir(parents=True, exist_ok=True)
    with atomic_output(output / "metrics.json", root=output) as temporary:
        temporary.write_text(
            json.dumps(aggregate, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    for name, rows in (
        ("metrics", metric_rows),
        ("per_seed_metrics", seed_metric_rows),
        ("per_step", step_rows),
        ("loss_curves", loss_rows),
    ):
        _csv(output / f"{name}.csv", tuple(rows[0]), rows)
    for label in _MODELS:
        with atomic_output(
            output / f"{label.lower()}-per_trajectory_step_errors_mean.npy", root=output
        ) as temporary:
            np.save(temporary, mean_matrices[label], allow_pickle=False)
        save_figure(
            _rollout_figure(
                {label: models[label]}, first["dataset"], first["trajectories"], seeds
            ),
            output / f"{label.lower()}-rollout.png",
        )
        if physical_selected:
            write_physics_arrays(
                output,
                physical_matrices[label],
                filename=f"{label.lower()}-physical_metrics.npz",
            )
        else:
            (output / f"{label.lower()}-physical_metrics.npz").unlink(missing_ok=True)
    physical_comparison_plots(
        (
            {label: model["physical_metrics"] for label, model in models.items()}
            if physical_selected
            else {}
        ),
        output,
        first["trajectories"],
        seeds=seeds,
    )
    save_figure(
        _rollout_figure(models, first["dataset"], first["trajectories"], seeds),
        output / "rollout.png",
    )
    save_figure(_metric_table(models, first["dataset"], seeds), output / "metrics.png")
    figure = _loss_figure(loss_rows, JOINT_LOSS_METRICS, "Epoch")
    save_figure(figure, output / "loss.png")
    if any(row["metric"] in PRETRAINING_METRICS for row in loss_rows):
        figure = _loss_figure(loss_rows, PRETRAINING_METRICS, "Pretraining epoch")
        save_figure(figure, output / "pretraining.png")
    else:
        (output / "pretraining.png").unlink(missing_ok=True)
    return output

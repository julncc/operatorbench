"""Compare full-rollout errors on the same initial fields across physical parameters."""

import csv
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.inference.parameter_overrides import fixed_parameters
from operatorbench.utils import atomic_output, read_json
from operatorbench.visualization.experiment_plots import save_figure


# Training list, evaluator keyword and horizontal-axis label for each experiment.
SWEEP_PARAMETERS = {
    "diffusivities": ("diffusivity", "Physical diffusivity κ"),
    "wave_speeds": ("wave_speed", "Wave speed c"),
    "principal_angles_degrees": ("principal_angle_degrees", "Principal-axis angle (degrees)"),
    "speed_multipliers": ("speed_multiplier", "Advection speed multiplier"),
}


def sweep_points(training, parameter="diffusivity"):
    """Construct seen and held-out points in the physical parameter's coordinates."""
    seen = sorted(training)
    if parameter == "principal_angle_degrees":
        # The axis of a symmetric tensor repeats after 180°, including the last gap.
        seen = sorted(float(value) % 180 for value in training)
    points = {value: "seen" for value in seen}
    if parameter == "diffusivity":
        for left, right in zip(seen, seen[1:]):
            points[sqrt(left * right)] = "interpolation"
        points[seen[0] / 2] = points[seen[-1] * 2] = "extrapolation"
    elif parameter == "principal_angle_degrees":
        for left, right in zip(seen, [*seen[1:], seen[0] + 180]):
            points[((left + right) / 2) % 180] = "interpolation" if len(seen) > 1 else "held_out"
    elif parameter in ("wave_speed", "speed_multiplier"):
        for left, right in zip(seen, seen[1:]):
            points[(left + right) / 2] = "interpolation"
        # Extend by half the adjacent spacing, keeping all speeds strictly positive.
        low_gap = seen[1] - seen[0] if len(seen) > 1 else seen[0]
        high_gap = seen[-1] - seen[-2] if len(seen) > 1 else seen[-1]
        lower = seen[0] - low_gap / 2
        points[lower if lower > 0 else seen[0] / 2] = "extrapolation"
        points[seen[-1] + high_gap / 2] = "extrapolation"
    else:
        raise ValueError(f"unknown sweep parameter: {parameter}")
    return dict(sorted(points.items()))


def _paired_errors(report, groups, models):
    """Align each model's errors by initial condition, independently of CSV order."""
    with (report / "per_trajectory.csv").open(newline="") as file:
        errors = {}
        for row in csv.DictReader(file):
            key = (row["model"], row["group_id"])
            if key in errors:
                raise ValueError(f"duplicate model and initial condition in {report}: {key}")
            errors[key] = float(row["full_relative_l2"])
    keys = {(model, group) for model in models for group in groups}
    if keys != errors.keys():
        raise ValueError(f"per-trajectory scores do not match the evaluation population in {report}")
    values = np.array([[errors[model, group] for group in groups] for model in models])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"invalid full-rollout relative L2 in {report}")
    return values


def write_sweep_summary(output, points, reports, *, parameter="diffusivity"):
    """Plot pointwise 95% bootstrap intervals with one shared resampling of ICs."""
    labels = dict(SWEEP_PARAMETERS.values())
    values = sorted(points)
    reference = read_json(reports[values[0]] / "evaluation.json")
    groups = sorted(record["group_id"] for record in reference["records"])
    if len(set(groups)) != len(groups) or not groups:
        raise ValueError("a fixed-parameter evaluation needs one record per initial condition")
    models = sorted(reference["models"])
    checkpoints = {model: reference["models"][model]["checkpoint_sha256"] for model in models}
    errors = []
    for value in values:
        report = reports[value]
        meta = read_json(report / "evaluation.json")
        if meta["training_source"] != reference["training_source"]:
            raise ValueError(f"training source differs in {report}")
        # Use identical grids, time spacing and population settings for each point.
        base = reference["training_source"]
        expected = fixed_parameters(base, **{parameter: value})
        ref_source = reference["source"]
        for key in ("N", "T", "solver_N", "solver_dt", "max_steps", "max_step"):
            if key in ref_source["parameters"]:
                expected[key] = ref_source["parameters"][key]
        if meta["source"] != {**ref_source, "parameters": expected}:
            raise ValueError(f"unexpected evaluation source at {parameter}={value} in {report}")
        if sorted(record["group_id"] for record in meta["records"]) != groups:
            raise ValueError(f"unpaired initial conditions in {report}")
        if {m: run["checkpoint_sha256"] for m, run in meta["models"].items()} != checkpoints:
            raise ValueError(f"checkpoint selection differs in {report}")
        errors.append(_paired_errors(report, groups, models))
    # Shape is (parameter value, model, IC). Reuse the same bootstrap indices in each cell.
    errors = np.stack(errors)
    rng = np.random.default_rng(0)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    means = errors.mean(axis=-1)
    low, high = np.quantile(errors[..., draws].mean(axis=-1), [0.025, 0.975], axis=-1)
    with atomic_output(output / f"by_{parameter}.csv") as tmp, tmp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((parameter, "test_type", "model", "n_ics", "mean_full_relative_l2",
                         "ci95_lower", "ci95_upper"))
        for i, value in enumerate(values):
            for j, model in enumerate(models):
                writer.writerow((value, points[value], model, len(groups),
                                 means[i, j], low[i, j], high[i, j]))

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    seen = [k for k in values if points[k] == "seen"]
    ax.scatter(seen, [0.02] * len(seen), transform=ax.get_xaxis_transform(),
               marker="|", s=80, color="black", label="Training values")
    for j, model in enumerate(models):
        line, = ax.plot(values, means[:, j], marker="o", ms=4, label=model)
        ax.fill_between(values, low[:, j], high[:, j], color=line.get_color(), alpha=0.15)
    ax.set(xscale="log" if parameter == "diffusivity" else "linear", xlabel=labels[parameter], ylabel="Mean full-rollout relative L2")
    ax.set_ylim(bottom=0)
    ax.legend()
    save_figure(fig, output / f"relative_l2_by_{parameter}.png")

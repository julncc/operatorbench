"""Reduce and plot physical observables without mixing seeds and trajectories.

Numerical metric functions supply prediction, reference and nonnegative error
curves for each trajectory. Observable curves may be signed. Population standard
deviations use ddof=0. Repeated runs first average each trajectory over seeds;
curve uncertainty then describes trajectories, while scalar uncertainty describes
the seed-level test means. This module neither reads fields nor selects records.
"""

from collections.abc import Mapping
from copy import deepcopy
import json
from pathlib import Path
import re
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np

from operatorbench.visualization.experiment_plots import save_figure
from operatorbench.utils import atomic_output, checked_output_path

_KINDS = ("prediction", "reference", "error")
_DESCRIPTORS = ("label", "unit", "error_label", "error_unit")
_COLORS = {"FNO": "#4069aa", "SNO": "#c7783f", "LSNO": "#08867f"}


def _selection(selection):
    if not isinstance(selection, Mapping):
        raise TypeError("physical metric selection must be a mapping")
    value = deepcopy(dict(selection))
    metrics = value.get("metrics")
    if not isinstance(metrics, list) or any(
        not isinstance(name, str) for name in metrics
    ):
        raise ValueError("physical selection metrics must be a list of names")
    if len(set(metrics)) != len(metrics):
        raise ValueError("physical selection metrics must not contain duplicates")
    json.dumps(value, sort_keys=True, allow_nan=False)
    return value


def _metric_name(name):
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]*", name) is None:
        raise ValueError(f"physical metric name must be lower snake_case: {name!r}")


def _descriptors(name, metric):
    _metric_name(name)
    if not isinstance(metric, Mapping):
        raise TypeError(f"physical metric {name} must be a mapping")
    result = {}
    for key in _DESCRIPTORS:
        value = metric.get(key)
        if not isinstance(value, str) or (
            key not in ("unit", "error_unit") and not value.strip()
        ):
            raise ValueError(f"physical metric {name} requires a string {key}")
        result[key] = value
    return result


def _arrays(arrays, *, count=None, steps=None):
    if not isinstance(arrays, Mapping) or not arrays:
        raise ValueError("physical metric arrays must be a nonempty mapping")
    shape = None
    for name, values in arrays.items():
        _metric_name(name)
        values = np.asarray(values)
        if values.dtype != np.float64 or values.ndim != 3 or values.shape[0] != 3:
            raise ValueError(
                f"physical metric {name} must be float64 (3,trajectory,step)"
            )
        if not values.shape[1] or not values.shape[2]:
            raise ValueError(
                f"physical metric {name} requires trajectories and forecast steps"
            )
        if not np.isfinite(values).all() or np.any(values[2] < 0):
            raise ValueError(
                f"physical metric {name} requires finite curves and nonnegative errors"
            )
        if shape is not None and values.shape != shape:
            raise ValueError(
                "physical metric arrays must share trajectory and step axes"
            )
        shape = values.shape
        if count is not None and values.shape[1] != count:
            raise ValueError(
                f"physical metric {name} must contain {count} ordered test trajectories"
            )
        if steps is not None and values.shape[2] != steps:
            raise ValueError(
                f"physical metric {name} must contain {steps} forecast steps"
            )
    return shape


def _summary(selection, descriptors, arrays):
    result = {"selection": deepcopy(selection), "metrics": {}}
    for name, values in arrays.items():
        metric = dict(descriptors[name])
        for index, kind in enumerate(_KINDS):
            metric[f"{kind}_mean"] = values[index].mean(axis=0).tolist()
            metric[f"{kind}_std"] = values[index].std(axis=0).tolist()
        for reduction, errors in (
            ("final", values[2, :, -1]),
            ("rollout", values[2].mean(axis=1)),
        ):
            metric[f"{reduction}_error_mean"] = float(errors.mean())
            metric[f"{reduction}_error_std"] = float(errors.std())
        result["metrics"][name] = metric
    return result


def summarize_physics(selection, records):
    """Return copied per-trajectory arrays and their equally weighted summaries.

    records is an ordered sequence of metric dictionaries. Each metric contains
    label, unit, error_label, error_unit and prediction/reference/error arrays.
    An empty selected metrics list returns (None, {}) and creates no report.
    """
    selection = _selection(selection)
    if not selection["metrics"]:
        return None, {}
    records = list(records)
    if not records or not isinstance(records[0], Mapping) or not records[0]:
        raise ValueError(
            "selected physical metrics require nonempty trajectory records"
        )
    descriptors = {
        name: _descriptors(name, metric) for name, metric in records[0].items()
    }
    stacked = {name: [] for name in descriptors}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != set(descriptors):
            raise ValueError(f"physical metric names differ for trajectory {index}")
        for name, metric in record.items():
            if _descriptors(name, metric) != descriptors[name]:
                raise ValueError(
                    f"physical metric {name} descriptors differ for trajectory {index}"
                )
            curves = [np.asarray(metric[kind], dtype=np.float64) for kind in _KINDS]
            if any(curve.ndim != 1 for curve in curves):
                raise ValueError(
                    f"physical metric {name} requires one-dimensional forecast curves"
                )
            stacked[name].append(np.stack(curves))
    arrays = {name: np.stack(values, axis=1) for name, values in stacked.items()}
    _arrays(arrays)
    return _summary(selection, descriptors, arrays), arrays


def validate_physics(summary, arrays, *, count=None, steps=None):
    """Require a saved single-run summary to agree with its ordered metric arrays."""
    if not isinstance(summary, Mapping) or set(summary) != {"selection", "metrics"}:
        raise ValueError("physical summary must contain selection and metrics")
    selection = _selection(summary["selection"])
    if not selection["metrics"]:
        raise ValueError("a saved physical summary must select metrics")
    _arrays(arrays, count=count, steps=steps)
    if not isinstance(summary["metrics"], Mapping) or set(summary["metrics"]) != set(
        arrays
    ):
        raise ValueError("physical summary and array metric names differ")
    descriptors = {
        name: _descriptors(name, metric) for name, metric in summary["metrics"].items()
    }
    expected = _summary(selection, descriptors, arrays)
    for name, metric in expected["metrics"].items():
        actual = summary["metrics"][name]
        if set(actual) != set(metric):
            raise ValueError(f"physical metric {name} summary fields differ")
        for key, value in metric.items():
            if key in _DESCRIPTORS:
                continue
            supplied = np.asarray(actual[key], dtype=np.float64)
            wanted = np.asarray(value, dtype=np.float64)
            if (
                supplied.shape != wanted.shape
                or not np.isfinite(supplied).all()
                or not np.allclose(supplied, wanted, rtol=1e-12, atol=1e-14)
            ):
                raise ValueError(
                    f"physical metric {name} summary {key} does not match arrays"
                )


def check_physics_alignment(summary, arrays, reference_summary, reference_arrays):
    """Require equal selected observables, descriptors and ordered reference values."""
    if summary is None or reference_summary is None:
        if summary is not reference_summary:
            raise ValueError(
                "physical metric selection differs between seeds or models"
            )
        return
    selection = json.dumps(summary["selection"], sort_keys=True, allow_nan=False)
    reference_selection = json.dumps(
        reference_summary["selection"], sort_keys=True, allow_nan=False
    )
    if selection != reference_selection or set(summary["metrics"]) != set(
        reference_summary["metrics"]
    ):
        raise ValueError("physical metric selection differs between seeds or models")
    for name, metric in reference_summary["metrics"].items():
        if _descriptors(name, summary["metrics"][name]) != _descriptors(name, metric):
            raise ValueError(
                f"physical metric {name} descriptors differ between seeds or models"
            )
        if not np.array_equal(arrays[name][1], reference_arrays[name][1]):
            raise ValueError(
                f"physical metric {name} references differ between seeds or models"
            )


def aggregate_physics(seed_summaries, seed_arrays):
    """Reduce matching seed reports, preserving signed observables and fixed references."""
    if not seed_summaries or len(seed_summaries) != len(seed_arrays):
        raise ValueError(
            "physical seed summaries and arrays must have matching nonzero length"
        )
    if all(summary is None for summary in seed_summaries):
        return None, {}
    if any(summary is None for summary in seed_summaries):
        raise ValueError("physical metric selection differs between seeds or models")
    first = seed_summaries[0]
    for summary, arrays in zip(seed_summaries, seed_arrays):
        validate_physics(summary, arrays)
        check_physics_alignment(summary, arrays, first, seed_arrays[0])
    arrays = {
        name: np.mean([values[name] for values in seed_arrays], axis=0)
        for name in first["metrics"]
    }
    descriptors = {
        name: _descriptors(name, metric) for name, metric in first["metrics"].items()
    }
    result = _summary(first["selection"], descriptors, arrays)
    for name, metric in result["metrics"].items():
        for index, kind in enumerate(_KINDS):
            seed_means = [values[name][index].mean(axis=0) for values in seed_arrays]
            metric[f"{kind}_seed_std"] = np.std(seed_means, axis=0).tolist()
        for reduction in ("final", "rollout"):
            values = [
                summary["metrics"][name][f"{reduction}_error_mean"]
                for summary in seed_summaries
            ]
            metric[f"{reduction}_error_mean"] = float(np.mean(values))
            metric[f"{reduction}_error_std"] = float(np.std(values))
    result["scalar_reduction"] = "Mean and SD across seed-level test-trajectory means."
    result["curve_reduction"] = (
        "Average each trajectory over seeds, then mean and SD over trajectories."
    )
    return result, arrays


def write_physics_arrays(output, arrays, *, filename="physical_metrics.npz"):
    """Publish float64 metric arrays inside an unlinked output directory."""
    if not arrays:
        return None
    _arrays(arrays)
    if Path(filename).name != filename or not filename.endswith(".npz"):
        raise ValueError("physical arrays filename must be a simple .npz filename")
    output = checked_output_path(output, root=output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    with atomic_output(path, root=output) as temporary:
        np.savez(temporary, **arrays)
    return path


def _owned_plots(output):
    output = checked_output_path(output, root=output)
    manifest = output / "physics" / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("physical plot manifest must not be a symlink")
    checked_output_path(manifest, root=output)
    if not manifest.exists():
        return manifest, []
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "plots"}
        or type(value["schema"]) is not int
        or value["schema"] != 1
        or not isinstance(value["plots"], list)
    ):
        raise ValueError(
            "physical plot manifest must contain schema 1 and owned PNG names"
        )
    names = value["plots"]
    if any(
        not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9_]*\.png", name) is None
        for name in names
    ):
        raise ValueError(
            "physical plot manifest names must be simple lower snake_case PNG filenames"
        )
    if len(set(names)) != len(names):
        raise ValueError("physical plot manifest must not contain duplicate PNG names")
    return manifest, names


def _publish_plot_manifest(manifest, previous_names, paths):
    names = [path.name for path in paths]
    for name in previous_names:
        if name not in names:
            (manifest.parent / name).unlink(missing_ok=True)
    if paths or manifest.exists():
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(manifest) as temporary:
            temporary.write_text(
                json.dumps({"schema": 1, "plots": names}, indent=2) + "\n",
                encoding="utf-8",
            )


def physical_comparison_plots(models, output, count, seeds=None):
    """Plot observable/reference curves and separate error curves with trajectory SD.

    Input values are physical summaries for matching models. References must be
    shared. Observable and error units appear on their separate axes. A manifest
    owns only this renderer's PNG names; reruns remove obsolete owned plots,
    including when metrics are disabled, while leaving unrelated files intact.
    """
    manifest, previous_names = _owned_plots(output)
    if not models:
        _publish_plot_manifest(manifest, previous_names, [])
        return []
    first = next(iter(models.values()))
    if first is None:
        if any(value is not None for value in models.values()):
            raise ValueError(
                "physical metric selection differs between compared models"
            )
        _publish_plot_manifest(manifest, previous_names, [])
        return []
    names = list(first["metrics"])
    selected = json.dumps(first["selection"], sort_keys=True, allow_nan=False)
    for label, summary in models.items():
        if summary is None:
            raise ValueError(
                f"physical metric selection differs for compared model {label}"
            )
        current_selection = json.dumps(
            summary["selection"], sort_keys=True, allow_nan=False
        )
        if current_selection != selected or set(summary["metrics"]) != set(names):
            raise ValueError(
                f"physical metric selection differs for compared model {label}"
            )
        for name in names:
            if _descriptors(name, summary["metrics"][name]) != _descriptors(
                name, first["metrics"][name]
            ):
                raise ValueError(
                    f"physical metric {name} descriptors differ for compared model {label}"
                )
            for key in ("reference_mean", "reference_std"):
                if not np.allclose(
                    summary["metrics"][name][key],
                    first["metrics"][name][key],
                    rtol=1e-12,
                    atol=1e-14,
                ):
                    raise ValueError(
                        f"physical metric {name} reference differs for compared model {label}"
                    )
    paths = []
    for name in names:
        metric = first["metrics"][name]
        figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        steps = np.arange(1, len(metric["reference_mean"]) + 1)
        positions = np.unique(
            np.append(
                np.arange(0, len(steps), max(1, len(steps) // 10)), len(steps) - 1
            )
        )
        reference_mean = np.asarray(metric["reference_mean"])
        reference_std = np.asarray(metric["reference_std"])
        axes[0].plot(
            steps, reference_mean, color="#323e49", linestyle="--", label="Reference"
        )
        axes[0].errorbar(
            steps[positions],
            reference_mean[positions],
            yerr=reference_std[positions],
            fmt="none",
            color="#323e49",
            capsize=2,
            alpha=0.4,
        )
        for label, summary in models.items():
            current = summary["metrics"][name]
            color = _COLORS.get(label)
            for axis, kind in zip(axes, ("prediction", "error")):
                mean = np.asarray(current[f"{kind}_mean"])
                std = np.asarray(current[f"{kind}_std"])
                axis.plot(steps, mean, label=label, color=color)
                deviation = std[positions]
                lower = (
                    np.minimum(mean[positions], deviation)
                    if kind == "error"
                    else deviation
                )
                axis.errorbar(
                    steps[positions],
                    mean[positions],
                    yerr=np.stack((lower, deviation)),
                    fmt="none",
                    color=color,
                    capsize=2,
                    alpha=0.5,
                )
        unit = f" [{metric['unit']}]" if metric["unit"] else ""
        axes[0].set_ylabel(fill(f"{metric['label']}{unit}", width=28), fontsize=9)
        axes[0].set_title(fill(metric["label"], width=45), fontsize=10)
        error_unit = f" [{metric['error_unit']}]" if metric["error_unit"] else ""
        axes[1].set_ylabel(
            fill(f"{metric['error_label']}{error_unit}", width=28), fontsize=9
        )
        axes[1].set(title="Prediction error", ylim=(0, None))
        axes[1].title.set_fontsize(10)
        for axis in axes:
            axis.set_xlabel("Forecast step", fontsize=9)
            axis.grid(True, alpha=0.25)
            axis.legend(frameon=False, fontsize=9)
        repetition = f" · {len(seeds)} seeds" if seeds is not None else ""
        figure.suptitle(f"{count} test trajectories{repetition}")
        reduction = (
            " after averaging each trajectory over seeds" if seeds is not None else ""
        )
        footer = f"Error bars: ±1 SD across test trajectories{reduction}; error lower bounds clipped at zero"
        figure.supxlabel(fill(footer, width=95), fontsize=9)
        path = Path(output) / "physics" / f"{name}.png"
        save_figure(figure, path)
        paths.append(path)
    _publish_plot_manifest(manifest, previous_names, paths)
    return paths

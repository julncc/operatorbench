"""Measure complex acoustic pressure on the fluid part of a Cartesian viewport.

pressure_re + i pressure_im follows the analytic exp(-i omega t) convention.
The static field named mask selects fluid cells by its exact configured value.
Uniform x/y coordinates denote cell centers; each selected cell has area |dx dy|.
Amplitude and phase errors retain spatial discrepancies rather than comparing
only their spatial means. Pressure power is the integral of |pressure|^2, an
amplitude proxy, not a claim of conserved acoustic energy on an open viewport.

Harmonic residuals include the last observed frame and use its fixed fluid RMS
pressure as the normalization. Reference residuals expose sampled-data rounding.
Aggregate replacement counts in provenance cannot locate sanitized fluid values;
the validity checks here concern the supplied values on the declared fluid mask.
"""

from collections.abc import Mapping
from numbers import Real

import numpy as np

from operatorbench.inference.physical_grid import coordinate_weights

_METRICS = ("amplitude", "phase", "harmonic", "pressure_power")
_OPTIONS = {"fluid_mask_value", "phase_amplitude_floor", "omega"}


def _scalar(value, name, *, positive=False):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real scalar")
    value = float(value)
    if not np.isfinite(value) or value < 0 or positive and value == 0:
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def _channel(channels, name):
    selected = [
        (index, channel)
        for index, channel in enumerate(channels)
        if channel.field_name == name
    ]
    if len(selected) != 1 or selected[0][1].component is not None:
        raise ValueError(
            f"acoustic metrics require exactly one scalar field named {name!r}"
        )
    return selected[0]


def _fluid(trajectory, value):
    index, _ = _channel(trajectory.static_channels, "mask")
    mask = np.asarray(trajectory.static_values)[..., index]
    if mask.shape != trajectory.targets.shape[1:3]:
        raise ValueError("acoustic mask must match the trajectory spatial shape")
    if not np.isfinite(mask).all() or not np.isin(mask, (0, 1)).all():
        raise ValueError("acoustic mask must contain exact finite binary values")
    fluid = mask == value
    if not np.any(fluid):
        raise ValueError(f"acoustic mask contains no fluid cells with value {value}")
    return fluid


def _pressure(values, real_index, imaginary_index, fluid, context):
    values = np.asarray(values)
    if values.dtype.kind not in "fiu":
        raise TypeError(f"{context} pressure must contain real numeric components")
    real = np.asarray(values[..., real_index][:, fluid], dtype=np.float64)
    imaginary = np.asarray(values[..., imaginary_index][:, fluid], dtype=np.float64)
    if not np.isfinite(real).all() or not np.isfinite(imaginary).all():
        raise ValueError(f"{context} pressure must be finite on fluid cells")
    return real + 1j * imaginary


def _rms(values, weights):
    return np.sqrt(np.sum(weights * np.abs(values) ** 2, axis=1) / weights.sum())


def _result(label, unit, error_label, prediction, reference, error):
    arrays = [
        np.asarray(value, dtype=np.float64) for value in (prediction, reference, error)
    ]
    if any(value.ndim != 1 or not np.isfinite(value).all() for value in arrays):
        raise ValueError(f"{label} must produce finite one-dimensional measurements")
    if np.any(arrays[2] < 0):
        raise ValueError(f"{label} errors must be nonnegative")
    return {
        "label": label,
        "unit": unit,
        "error_label": error_label,
        "error_unit": unit,
        "prediction": arrays[0],
        "reference": arrays[1],
        "error": arrays[2],
    }


def _phase(prediction, reference, weights, floor):
    errors = []
    for index, (predicted, actual) in enumerate(zip(prediction, reference)):
        amplitude = np.abs(actual)
        selected = amplitude > floor
        if not np.any(selected):
            raise ValueError(
                f"phase is undefined at forecast step {index + 1}: no reference amplitude exceeds the floor"
            )
        if np.any(np.abs(predicted[selected]) == 0):
            raise ValueError(
                f"phase is undefined at forecast step {index + 1}: predicted pressure is zero on reference support"
            )
        selected_weights = weights[selected] * amplitude[selected] ** 2
        angle = np.angle(predicted[selected] * np.conj(actual[selected]))
        errors.append(
            np.sqrt(np.sum(selected_weights * angle**2) / selected_weights.sum())
        )
    errors = np.asarray(errors, dtype=np.float64)
    return _result(
        "Reference-weighted wrapped phase RMS error",
        "rad",
        "Wrapped phase RMS error",
        errors.copy(),
        np.zeros_like(errors),
        errors,
    )


def _omega(trajectory, options):
    if "omega" in options:
        value = options["omega"]
    else:
        scalars = trajectory.provenance.get("scalars", {})
        if "omega" not in scalars:
            raise ValueError(
                "harmonic metrics require omega in provenance scalars or an explicit omega option"
            )
        description = scalars["omega"]
        value = (
            description.get("values")
            if isinstance(description, Mapping)
            else description
        )
        array = np.asarray(value)
        if array.size != 1:
            raise ValueError(
                "harmonic omega must be one constant scalar for the trajectory"
            )
        value = array.reshape(-1)[0]
    return _scalar(value, "omega", positive=True)


def _harmonic(
    trajectory,
    prediction,
    reference,
    weights,
    real_index,
    imaginary_index,
    fluid,
    options,
):
    times = np.asarray(trajectory.times, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) != len(trajectory.values)
        or not np.isfinite(times).all()
    ):
        raise ValueError(
            "harmonic metrics require finite time coordinates for every trajectory frame"
        )
    if np.any(np.diff(times) <= 0):
        raise ValueError(
            "harmonic metrics require strictly increasing physical time coordinates"
        )
    history = trajectory.history
    if (
        not isinstance(history, int)
        or isinstance(history, bool)
        or not 1 <= history < len(times)
    ):
        raise ValueError(
            "harmonic metrics require a nonempty observed history and forecast"
        )
    anchor = _pressure(
        trajectory.values[history - 1 : history],
        real_index,
        imaginary_index,
        fluid,
        "observed anchor",
    )
    scale = float(_rms(anchor, weights)[0])
    if scale == 0:
        raise ValueError(
            "harmonic normalization is undefined for zero observed fluid RMS pressure"
        )
    intervals = np.diff(times[history - 1 :])
    rotation = np.exp(-1j * _omega(trajectory, options) * intervals)[:, None]
    predicted_residual = prediction - rotation * np.concatenate(
        (anchor, prediction[:-1]), axis=0
    )
    reference_residual = reference - rotation * np.concatenate(
        (anchor, reference[:-1]), axis=0
    )
    return _result(
        "Normalized harmonic residual RMS",
        "dimensionless",
        "Normalized harmonic-residual RMS error",
        _rms(predicted_residual, weights) / scale,
        _rms(reference_residual, weights) / scale,
        _rms(predicted_residual - reference_residual, weights) / scale,
    )


def evaluate_acoustic(trajectory, prediction, metrics, options):
    """Return selected per-step acoustic measurements and physical-unit errors.

    Phase weights are cell area times reference amplitude squared; the fixed
    amplitude floor selects support using reference values alone. Zero predicted
    pressure on that support is undefined and raises instead of being discarded.
    No metric aligns away global phase, fits scales or assumes a closed domain.
    """
    if not isinstance(metrics, (list, tuple)) or any(
        not isinstance(name, str) for name in metrics
    ):
        raise TypeError("acoustic metrics must be a list or tuple of metric names")
    if len(set(metrics)) != len(metrics) or set(metrics) - set(_METRICS):
        raise ValueError(
            f"acoustic metrics must be distinct selections from {_METRICS}"
        )
    if not isinstance(options, Mapping):
        raise TypeError("acoustic metric options must be a mapping")
    if set(options) - _OPTIONS:
        raise ValueError(
            f"unsupported acoustic metric options: {sorted(set(options) - _OPTIONS)}"
        )
    if not metrics:
        return {}
    mask_value = options.get("fluid_mask_value", 1)
    if (
        not isinstance(mask_value, int)
        or isinstance(mask_value, bool)
        or mask_value not in (0, 1)
    ):
        raise ValueError("fluid_mask_value must be the integer zero or one")
    floor = _scalar(options.get("phase_amplitude_floor", 0), "phase_amplitude_floor")
    real_index, real_channel = _channel(trajectory.channels, "pressure_re")
    imaginary_index, imaginary_channel = _channel(trajectory.channels, "pressure_im")
    if real_channel.unit != imaginary_channel.unit:
        raise ValueError(
            "real and imaginary pressure components must have matching units"
        )
    target = np.asarray(trajectory.targets)
    predicted_values = np.asarray(prediction)
    if (
        target.ndim != 4
        or predicted_values.shape != target.shape
        or not target.shape[0]
    ):
        raise ValueError(
            "acoustic predictions must match nonempty (forecast_step, x, y, channel) targets"
        )
    fluid = _fluid(trajectory, mask_value)
    weights = coordinate_weights(trajectory.x, trajectory.y)
    if weights.shape != fluid.shape:
        raise ValueError(
            "physical coordinates must match the acoustic mask spatial shape"
        )
    weights = weights[fluid]
    predicted = _pressure(
        predicted_values, real_index, imaginary_index, fluid, "predicted"
    )
    reference = _pressure(target, real_index, imaginary_index, fluid, "reference")
    amplitude, true_amplitude = np.abs(predicted), np.abs(reference)
    pressure_unit = real_channel.unit or "native pressure"
    result = {}
    for name in metrics:
        if name == "amplitude":
            result[name] = _result(
                "Fluid pressure amplitude RMS",
                pressure_unit,
                "Pressure-amplitude RMS error",
                _rms(amplitude, weights),
                _rms(true_amplitude, weights),
                _rms(amplitude - true_amplitude, weights),
            )
        elif name == "phase":
            result[name] = _phase(predicted, reference, weights, floor)
        elif name == "harmonic":
            result[name] = _harmonic(
                trajectory,
                predicted,
                reference,
                weights,
                real_index,
                imaginary_index,
                fluid,
                options,
            )
        elif name == "pressure_power":
            predicted_power = np.sum(weights * amplitude**2, axis=1)
            reference_power = np.sum(weights * true_amplitude**2, axis=1)
            x_unit = trajectory.coordinate_units.get("x") or "native x"
            y_unit = trajectory.coordinate_units.get("y") or "native y"
            unit = f"({pressure_unit})^2 * ({x_unit}) * ({y_unit})"
            result[name] = _result(
                "Fluid integral of pressure amplitude squared (power proxy)",
                unit,
                "Absolute pressure-power proxy error",
                predicted_power,
                reference_power,
                np.abs(predicted_power - reference_power),
            )
    return result

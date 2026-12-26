"""Physical flow diagnostics for density, pressure and Cartesian velocity fields.

Evaluate physical-unit predictions on the observed uniform cell-center grid.
Mass, momentum and energies are cell-area integrals. Vorticity is dv_y/dx-dv_x/dy
with centered periodic x derivatives and nonperiodic y derivatives. Its reported
observable is spatial RMS and its error is the field RMSE. Enstrophy is half the
integral of squared vorticity; neither enstrophy nor energy is assumed conserved.

The stored-frame mass balance uses the observed last-history mass and boundary
row fluxes, trapezoid-integrated over the actual observation times. Boundary-row
values approximate physical face fluxes; this is not a discrete solver budget.
Temperature means the native p/rho proxy, with gas constant one by convention,
and is mass weighted. Turbulent RMS subtracts the Favre mean along periodic x at
each y before computing a density-weighted domain RMS. Positive density is
required for that weighting; thermodynamic quantities additionally require
positive pressure. No negative states are clipped and no cooling law is inferred.
"""

from collections.abc import Mapping

import numpy as np

from operatorbench.inference.physical_grid import (
    coordinate_weights,
    derivative,
    integrate,
)

_METRICS = {
    "mass",
    "mass_balance",
    "momentum",
    "kinetic_energy",
    "enstrophy",
    "vorticity",
    "turbulent_rms",
    "positivity",
    "temperature",
    "cold_mass_fraction",
    "temperature_histogram",
    "internal_energy",
    "total_energy",
}
_OPTIONS = {"gamma", "cold_temperature", "temperature_bins"}
_THERMODYNAMIC = {
    "temperature",
    "cold_mass_fraction",
    "temperature_histogram",
    "internal_energy",
    "total_energy",
}


def _selected(metrics, options):
    if not isinstance(metrics, (list, tuple)) or any(
        not isinstance(name, str) for name in metrics
    ):
        raise TypeError("flow metrics must be an ordered list or tuple of names")
    if len(set(metrics)) != len(metrics):
        raise ValueError("flow metrics must be distinct")
    if set(metrics) - _METRICS:
        raise ValueError(f"unknown flow metrics: {sorted(set(metrics) - _METRICS)}")
    if not isinstance(options, Mapping):
        raise TypeError("flow options must be a mapping")
    if set(options) - _OPTIONS:
        raise ValueError(f"unknown flow options: {sorted(set(options) - _OPTIONS)}")
    return set(metrics)


def _positive_option(options, name, *, minimum=0):
    value = options.get(name)
    if isinstance(value, (bool, str)) or not np.isscalar(value):
        raise ValueError(
            f"flow option {name} must be an explicit finite number greater than {minimum}"
        )
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"flow option {name} must be an explicit finite number greater than {minimum}"
        ) from error
    if not np.isfinite(number) or number <= minimum:
        raise ValueError(
            f"flow option {name} must be an explicit finite number greater than {minimum}"
        )
    return number


def _bins(options):
    supplied = np.asarray(options.get("temperature_bins"))
    if supplied.ndim != 1 or len(supplied) < 2 or supplied.dtype.kind not in "iuf":
        raise ValueError(
            "temperature_bins must contain at least two explicit positive increasing finite edges"
        )
    edges = supplied.astype(np.float64)
    if (
        not np.isfinite(edges).all()
        or np.any(edges <= 0)
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError(
            "temperature_bins must contain at least two explicit positive increasing finite edges"
        )
    return edges


def _arrays(trajectory, prediction):
    reference = np.asarray(trajectory.targets)
    predicted = np.asarray(prediction)
    if reference.ndim != 4 or predicted.shape != reference.shape:
        raise ValueError(
            "flow predictions must match trajectory.targets with shape (step,x,y,channel)"
        )
    if reference.shape[0] == 0 or reference.shape[-1] != len(trajectory.channels):
        raise ValueError(
            "flow trajectories require forecast steps and matching channel descriptors"
        )
    for label, values in (("prediction", predicted), ("reference", reference)):
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"flow {label} values must be finite and real")
    return predicted, reference


def _channel_index(trajectory, field, component=None):
    found = [
        index
        for index, channel in enumerate(trajectory.channels)
        if (channel.field_name, channel.component) == (field, component)
    ]
    if len(found) != 1:
        raise ValueError(
            f"flow metric requires exactly one channel {(field, component)!r}"
        )
    return found[0]


def _pair(trajectory, arrays, field, component=None):
    index = _channel_index(trajectory, field, component)
    return tuple(values[..., index].astype(np.float64, copy=False) for values in arrays)


def _strictly_positive(values, label):
    for role, array in zip(("prediction", "reference"), values):
        if np.any(array <= 0):
            raise ValueError(
                f"{label} requires strictly positive {role} values; nonpositive states are not clipped"
            )


def _descriptor(label, unit, predicted, reference, *, error=None, error_label=None):
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    discrepancy = (
        np.abs(predicted - reference)
        if error is None
        else np.asarray(error, dtype=np.float64)
    )
    if (
        predicted.ndim != 1
        or predicted.shape != reference.shape
        or discrepancy.shape != predicted.shape
        or not np.isfinite(predicted).all()
        or not np.isfinite(reference).all()
        or not np.isfinite(discrepancy).all()
        or np.any(discrepancy < 0)
    ):
        raise ValueError(
            f"{label} must produce finite step vectors and nonnegative errors"
        )
    return {
        "label": label,
        "unit": unit,
        "error_label": error_label or f"Absolute {label.lower()} error",
        "error_unit": unit,
        "prediction": predicted,
        "reference": reference,
        "error": discrepancy,
    }


def _mass_balance(trajectory, density, velocity_y, mass):
    """Approximate the signed M-M_anchor+integrated outward-y-flux residual."""
    history = trajectory.history
    times = np.asarray(trajectory.times, dtype=np.float64)
    if (
        times.ndim != 1
        or len(times) != history + len(mass[0])
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "mass_balance requires all strictly increasing physical observation times"
        )
    anchor = np.asarray(trajectory.context[-1])
    rho_index = _channel_index(trajectory, "density")
    vy_index = _channel_index(trajectory, "velocity", "y")
    anchor_density = anchor[..., rho_index].astype(np.float64)
    anchor_vy = anchor[..., vy_index].astype(np.float64)
    if not np.isfinite(anchor_density).all() or not np.isfinite(anchor_vy).all():
        raise ValueError(
            "mass_balance requires finite observed last-history density and velocity"
        )
    minimum, maximum = int(np.argmin(trajectory.y)), int(np.argmax(trajectory.y))
    weights = coordinate_weights(trajectory.x, trajectory.y)
    dx = weights[0, 0] / abs(float(trajectory.y[1]) - float(trajectory.y[0]))

    def flux(rho, vy):
        return dx * np.sum(
            rho[..., :, maximum] * vy[..., :, maximum]
            - rho[..., :, minimum] * vy[..., :, minimum],
            axis=-1,
        )

    anchor_mass = float(integrate(anchor_density, trajectory.x, trajectory.y))
    anchor_flux = float(flux(anchor_density, anchor_vy))
    intervals = np.diff(times[history - 1 :])
    residuals = []
    for rho, vy, masses in zip(density, velocity_y, mass):
        fluxes = np.concatenate(([anchor_flux], flux(rho, vy)))
        accumulated = np.cumsum(0.5 * (fluxes[:-1] + fluxes[1:]) * intervals)
        residuals.append(masses - anchor_mass + accumulated)
    return tuple(residuals)


def evaluate_flow(trajectory, prediction, metrics, options):
    """Return selected physical diagnostic curves and their reference discrepancies.

    Each descriptor contains label/unit/error_label/error_unit and float64
    prediction/reference/error vectors in forecast-step order. Observable
    discrepancies are absolute, without unstable division by a zero reference.
    Histogram fractions include explicit underflow/overflow bins; interior bins
    are left-closed/right-open except for the final bin's included upper edge.
    """
    selected = _selected(metrics, options)
    if not selected:
        return {}
    arrays = _arrays(trajectory, prediction)
    weights = coordinate_weights(trajectory.x, trajectory.y)
    if arrays[0].shape[1:3] != weights.shape:
        raise ValueError("flow grid coordinates must match prediction x,y axes")
    area = float(weights.sum())
    output = {}

    def integral(values):
        return integrate(values, trajectory.x, trajectory.y)

    def put(name, label, unit, values, **kwargs):
        output[name] = _descriptor(label, unit, *values, **kwargs)

    density_metrics = (
        {"mass", "mass_balance", "momentum", "kinetic_energy", "turbulent_rms"}
        | _THERMODYNAMIC
        | {"positivity"}
    )
    density = (
        _pair(trajectory, arrays, "density") if selected & density_metrics else None
    )
    mass = tuple(integral(rho) for rho in density) if density is not None else None
    pressure = (
        _pair(trajectory, arrays, "pressure")
        if selected & (_THERMODYNAMIC | {"positivity"})
        else None
    )
    velocity_metrics = {
        "momentum",
        "kinetic_energy",
        "enstrophy",
        "vorticity",
        "turbulent_rms",
        "total_energy",
    }
    vx = (
        _pair(trajectory, arrays, "velocity", "x")
        if selected & velocity_metrics
        else None
    )
    vy = (
        _pair(trajectory, arrays, "velocity", "y")
        if selected & (velocity_metrics | {"mass_balance"})
        else None
    )

    if "mass" in selected:
        put("mass", "Mass", "native density × area", mass)
    if "mass_balance" in selected:
        put(
            "mass_balance",
            "Approximate stored-frame mass-balance residual",
            "native density × area",
            _mass_balance(trajectory, density, vy, mass),
        )
    if "momentum" in selected:
        for component, velocities in (("x", vx), ("y", vy)):
            put(
                f"momentum_{component}",
                f"Momentum {component}",
                "native density × velocity × area",
                tuple(
                    integral(rho * velocity)
                    for rho, velocity in zip(density, velocities)
                ),
            )
    kinetic = None
    if selected & {"kinetic_energy", "total_energy"}:
        kinetic = tuple(
            0.5 * integral(rho * (u**2 + v**2)) for rho, u, v in zip(density, vx, vy)
        )
    if "kinetic_energy" in selected:
        put(
            "kinetic_energy",
            "Kinetic energy",
            "native density × velocity² × area",
            kinetic,
        )
    if selected & {"enstrophy", "vorticity"}:
        omega = tuple(
            derivative(v, trajectory.x, -2, True)
            - derivative(u, trajectory.y, -1, False)
            for u, v in zip(vx, vy)
        )
        if "enstrophy" in selected:
            put(
                "enstrophy",
                "Enstrophy",
                "native vorticity² × area",
                tuple(0.5 * integral(values**2) for values in omega),
            )
        if "vorticity" in selected:
            put(
                "vorticity",
                "Vorticity RMS",
                "native vorticity",
                tuple(np.sqrt(integral(values**2) / area) for values in omega),
                error=np.sqrt(integral((omega[0] - omega[1]) ** 2) / area),
                error_label="Vorticity field RMSE",
            )
    if "turbulent_rms" in selected:
        _strictly_positive(density, "Favre turbulent RMS density")
        values = []
        for rho, u, v, total_mass in zip(density, vx, vy, mass):
            profile_mass = rho.sum(axis=-2, keepdims=True)
            mean_u = (rho * u).sum(axis=-2, keepdims=True) / profile_mass
            mean_v = (rho * v).sum(axis=-2, keepdims=True) / profile_mass
            values.append(
                np.sqrt(
                    integral(rho * ((u - mean_u) ** 2 + (v - mean_v) ** 2)) / total_mass
                )
            )
        put(
            "turbulent_rms",
            "Favre turbulent RMS after removing the mean shear profile",
            "native velocity",
            values,
        )
    if "positivity" in selected:
        for field, values in (("density", density), ("pressure", pressure)):
            put(
                f"{field}_nonpositive_fraction",
                f"Nonpositive {field} area fraction",
                "1",
                tuple(integral(value <= 0) / area for value in values),
            )

    temperature = None
    if selected & _THERMODYNAMIC:
        _strictly_positive(density, "Thermodynamic density")
        _strictly_positive(pressure, "Thermodynamic pressure")
        temperature = tuple(p / rho for p, rho in zip(pressure, density))
    if "temperature" in selected:
        put(
            "temperature",
            "Mass-weighted native p/rho temperature proxy",
            "native pressure / density",
            tuple(
                integral(rho * proxy) / total
                for rho, proxy, total in zip(density, temperature, mass)
            ),
        )
    if "cold_mass_fraction" in selected:
        threshold = _positive_option(options, "cold_temperature")
        put(
            "cold_mass_fraction",
            f"Cold mass fraction (native p/rho < {threshold:g})",
            "1",
            tuple(
                integral(rho * (proxy < threshold)) / total
                for rho, proxy, total in zip(density, temperature, mass)
            ),
        )
    if "temperature_histogram" in selected:
        edges = _bins(options)
        intervals = [
            (
                "underflow",
                f"native p/rho < {edges[0]:g}",
                lambda proxy: proxy < edges[0],
            )
        ]
        for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            final = index == len(edges) - 2
            intervals.append(
                (
                    f"{index:03d}",
                    f"{low:g} ≤ native p/rho {'≤' if final else '<'} {high:g}",
                    lambda proxy, low=low, high=high, final=final: (proxy >= low)
                    & ((proxy <= high) if final else (proxy < high)),
                )
            )
        intervals.append(
            (
                "overflow",
                f"native p/rho > {edges[-1]:g}",
                lambda proxy: proxy > edges[-1],
            )
        )
        for suffix, label, select in intervals:
            put(
                f"temperature_histogram_{suffix}",
                f"Mass fraction ({label})",
                "1",
                tuple(
                    integral(rho * select(proxy)) / total
                    for rho, proxy, total in zip(density, temperature, mass)
                ),
            )
    if selected & {"internal_energy", "total_energy"}:
        gamma = _positive_option(options, "gamma", minimum=1)
        internal = tuple(integral(p) / (gamma - 1) for p in pressure)
        if "internal_energy" in selected:
            put(
                "internal_energy", "Internal energy", "native pressure × area", internal
            )
        if "total_energy" in selected:
            put(
                "total_energy",
                "Total internal plus kinetic energy",
                "native energy",
                tuple(k + u for k, u in zip(kinetic, internal)),
            )
    return output

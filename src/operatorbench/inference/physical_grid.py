"""Quadrature and derivatives on uniform Cartesian cell-center coordinates.

Spatial vectors may ascend or descend. Every stored cell has area |dx*dy|;
there are no half-weighted endpoint samples. Integrals use the final x,y axes.
Periodic derivatives use a centered two-neighbor stencil, including its zero
response on a two-cell periodic axis. Nonperiodic derivatives never wrap: their
interior stencil is centered and their edges use second-order one-sided values
with at least three cells, or first-order values with two cells.
"""

import numpy as np


def _spacing(coordinates):
    """Validate finite, monotone cell centers and return their signed spacing."""
    supplied = np.asarray(coordinates)
    if supplied.ndim != 1 or supplied.size < 2 or supplied.dtype.kind not in "iuf":
        raise ValueError(
            "coordinates must be a real vector with at least two cell centers"
        )
    values = supplied.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("coordinates must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        differences = np.diff(values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError("coordinates must be strictly monotone")
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = float(values[-1] / (values.size - 1) - values[0] / (values.size - 1))
    if not np.isfinite(spacing):
        raise ValueError("coordinate spacing must be finite")
    precision = (
        np.finfo(supplied.dtype).eps
        if supplied.dtype.kind == "f"
        else np.finfo(np.float64).eps
    )
    tolerance = 4 * precision * max(float(np.max(np.abs(values))), abs(spacing))
    if not np.allclose(differences, spacing, rtol=1e-10, atol=tolerance):
        raise ValueError("coordinates must be uniformly spaced Cartesian cell centers")
    return float(spacing)


def _values(array):
    values = np.asarray(array)
    if values.dtype.kind not in "biufc" or not np.isfinite(values).all():
        raise ValueError("spatial values must be finite numeric arrays")
    dtype = np.complex128 if values.dtype.kind == "c" else np.float64
    return values.astype(dtype, copy=False)


def coordinate_weights(x, y):
    """Return float64 Cartesian cell areas with shape (len(x),len(y))."""
    dx, dy = _spacing(x), _spacing(y)
    area = abs(dx * dy)
    if not np.isfinite(area) or area == 0:
        raise ValueError("Cartesian cell area must be finite and positive")
    return np.full((len(x), len(y)), area, dtype=np.float64)


def integrate(array, x, y):
    """Integrate final x,y cell-center axes, retaining any leading dimensions."""
    values = _values(array)
    weights = coordinate_weights(x, y)
    if values.ndim < 2 or values.shape[-2:] != weights.shape:
        raise ValueError(
            "integrated values must end with the declared x,y coordinate sizes"
        )
    return np.sum(values, axis=(-2, -1)) * weights[0, 0]


def derivative(array, coordinates, axis, periodic):
    """Differentiate a named array axis using signed physical cell spacing.

    No Fourier assumption is used. A periodic axis of length two has identical
    left and right neighbors and therefore an exactly zero centered derivative.
    """
    values = _values(array)
    spacing = _spacing(coordinates)
    if (
        not isinstance(axis, int)
        or isinstance(axis, bool)
        or not -values.ndim <= axis < values.ndim
    ):
        raise ValueError("derivative axis must name an existing array axis")
    if not isinstance(periodic, bool):
        raise TypeError("periodic must be a boolean")
    axis %= values.ndim
    if values.shape[axis] != len(coordinates):
        raise ValueError("derivative coordinate count must match its array axis")
    if periodic:
        return (np.roll(values, -1, axis=axis) - np.roll(values, 1, axis=axis)) / (
            2 * spacing
        )
    order = 2 if len(coordinates) >= 3 else 1
    return np.gradient(values, spacing, axis=axis, edge_order=order)
